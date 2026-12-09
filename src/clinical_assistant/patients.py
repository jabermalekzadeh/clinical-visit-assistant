import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone

from fastapi import HTTPException

from .speech import read_json


@contextmanager
def chart_database(visits):
    visits.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = visits / "patients.sqlite3"
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS patients (
                chart_number INTEGER PRIMARY KEY,
                id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS patient_visits (
                visit_id TEXT PRIMARY KEY NOT NULL,
                patient_id TEXT NOT NULL REFERENCES patients(id),
                visited_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS visits_by_patient ON patient_visits(patient_id, visited_at DESC);
            CREATE TABLE IF NOT EXISTS patient_profiles (
                id TEXT PRIMARY KEY NOT NULL,
                patient_id TEXT NOT NULL REFERENCES patients(id),
                revision INTEGER NOT NULL,
                source_version TEXT NOT NULL,
                provider TEXT NOT NULL,
                document TEXT NOT NULL,
                created_at TEXT NOT NULL,
                approved_at TEXT,
                approved_by TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_profile_draft ON patient_profiles(patient_id)
                WHERE approved_at IS NULL;
            CREATE INDEX IF NOT EXISTS approved_profiles ON patient_profiles(patient_id, approved_at DESC);
        """)
        with db:
            yield db


def patient_row(db, patient_id):
    row = db.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "This patient chart could not be found.")
    return dict(row)


def create_patient(visits, patient_id, name):
    with chart_database(visits) as db:
        db.execute("INSERT INTO patients (id, name) VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                   (patient_id, name))
        patient = patient_row(db, patient_id)
        if patient["name"] != name:
            raise HTTPException(409, "This chart already exists under a different name.")
        return patient


def list_patients(visits):
    with chart_database(visits) as db:
        return [dict(row) for row in db.execute("SELECT * FROM patients ORDER BY name COLLATE NOCASE, chart_number")]


def visit_patient(visit):
    if not visit.is_dir():
        raise HTTPException(404, "This visit could not be found.")
    with chart_database(visit.parent) as db:
        row = db.execute("""
            SELECT p.* FROM patients p JOIN patient_visits v ON p.id = v.patient_id
            WHERE v.visit_id = ?
        """, (visit.name,)).fetchone()
        return dict(row) if row else None


def bind_visit(visit, patient_id, *, legacy_audio=None):
    """Reserve ownership before publishing audio. An interrupted upload can retry the same reservation."""
    with chart_database(visit.parent) as db:
        db.execute("BEGIN IMMEDIATE")
        if patient_id is not None:
            patient_row(db, patient_id)
        owner = db.execute("SELECT patient_id FROM patient_visits WHERE visit_id = ?", (visit.name,)).fetchone()
        if owner is not None:
            if owner["patient_id"] != patient_id:
                raise HTTPException(409, "This visit is already linked to a patient. Reopen its original chart.")
            return
        if patient_id is None:
            if visit.is_dir():  # An older recorder may retry an existing, unassigned upload.
                return
            raise HTTPException(422, "Select a patient before recording a new visit.")
        if visit.is_dir() and legacy_audio is None:
            raise HTTPException(409, "Open the saved visit and use Link this visit to choose its patient.")
        visited_at = (datetime.fromtimestamp(legacy_audio.stat().st_mtime, timezone.utc) if legacy_audio
                      else datetime.now(timezone.utc))
        db.execute("INSERT INTO patient_visits (visit_id, patient_id, visited_at) VALUES (?, ?, ?)",
                   (visit.name, patient_id, visited_at.isoformat()))


def signed_visits(db, visits, patient_id, before_visit=None, before_time=None):
    patient_row(db, patient_id)
    cutoff = before_time
    if before_visit:
        current = db.execute("SELECT patient_id, visited_at FROM patient_visits WHERE visit_id=?",
                             (before_visit,)).fetchone()
        if current:
            if current["patient_id"] != patient_id:
                raise HTTPException(404, "This visit does not belong to the selected chart.")
            cutoff = min(current["visited_at"], cutoff) if cutoff else current["visited_at"]
        # A live recording receives its visit ID before the browser uploads it.
    rows = db.execute("""
        SELECT visit_id, visited_at FROM patient_visits WHERE patient_id = ? AND visit_id != ?
          AND (? IS NULL OR visited_at < ?)
        ORDER BY visited_at DESC, visit_id
    """, (patient_id, before_visit or "", cutoff, cutoff)).fetchall()
    for row in rows:
        path = visits / row["visit_id"] / "signed-note.json"
        if not path.is_file():
            continue
        note = read_json(path)["draft"]
        if note["status"] == "signed":
            yield dict(row), note


def signed_history(visits, patient_id):
    with chart_database(visits) as db:
        return [
            {**row, "signed_at": note["signed_at"], "signed_by": note["signed_by"],
             "reason": next((p["text"] for p in note["items"] if p["section"] in ("reason", "reported")), "")}
            for row, note in signed_visits(db, visits, patient_id)
        ]
