from uuid import uuid4

import pytest

from clinical_assistant import patients


@pytest.fixture
def chart_id(tmp_path):
    patient_id = str(uuid4())
    patients.create_patient(tmp_path, patient_id, "Example Patient")
    return patient_id
