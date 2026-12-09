"""Generate a draft from attributed text through the OpenAI Responses API."""

import json
import os
import socket
import ssl
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import ValidationError

from .note_model import (CONVERSATION_SYSTEM, InvalidDraft, ModelUnavailable, NARRATIVE_SYSTEM,
                         NarrativeDraft, ReviewTurn, numbered_dialogue)


MODEL = "gpt-6.2-sol"
RESPONSES_URL = "https://api.openai.com/v1/responses"


class NoRedirect(HTTPRedirectHandler):
    """Keep the API key and visit text on the requested HTTPS endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_api_request(request):
    # The standard opener honors the server's proxy and NO_PROXY settings.
    return build_opener(NoRedirect).open(request, timeout=120)


def connection_message(error):
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, socket.gaierror):
        return "The recorder could not resolve the OpenAI or proxy hostname. Check the server's DNS and HTTPS proxy settings."
    if isinstance(reason, ssl.SSLCertVerificationError):
        return "The recorder could not verify the OpenAI connection's TLS certificate. Check the server's trusted certificates."
    if isinstance(reason, TimeoutError):
        return "The OpenAI connection timed out. Your visit is saved. Try the request again."
    if str(reason).startswith("Tunnel connection failed:"):
        return "The configured proxy could not open a connection to api.openai.com. Check its access settings."
    return "The recorder could not reach api.openai.com. Check the server's network connection and HTTPS proxy settings."


def has_server_key():
    return bool(os.environ.get("OPENAI_API_KEY", "").strip())


def suggest(turns, api_key=None, *, instructions=NARRATIVE_SYSTEM, review=None):
    return structured_response(turns, api_key, instructions, review, NarrativeDraft, "visit_note").items


def review_turn(turns, context, api_key=None):
    return structured_response(turns, api_key, CONVERSATION_SYSTEM, context, ReviewTurn, "note_review")


def structured_response(turns, api_key, instructions, review, response_type, name, *,
                        context_label="Doctor's editing request"):
    key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
    if not key:
        raise ModelUnavailable("Enter an OpenAI API key in the recorder or set OPENAI_API_KEY on the server.")
    if not key.isascii() or not key.isprintable():
        raise ModelUnavailable("Enter a valid OpenAI API key.")
    schema = response_type.model_json_schema()
    # Enforce text lengths with Pydantic after receipt. The API supports a subset of JSON Schema.
    for obj in [schema, *schema.get("$defs", {}).values()]:
        properties = obj.get("properties", {})
        if properties:
            obj["required"] = list(properties)
        for field in properties.values():
            field.pop("minLength", None)
            field.pop("maxLength", None)
            field.pop("default", None)
    payload = {
        "model": MODEL, "instructions": instructions, "input": numbered_dialogue(turns, review, context_label),
        "reasoning": {"effort": "low"}, "max_output_tokens": 3600, "store": False,
        "text": {"format": {"type": "json_schema", "name": name, "strict": True,
                            "schema": schema}},
    }
    request = Request(RESPONSES_URL, data=json.dumps(payload).encode(), method="POST",
                      headers={"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    try:
        with open_api_request(request) as response:
            result = json.load(response)
    except HTTPError as error:
        messages = {401: "OpenAI rejected the API key. Check the key and try again.",
                    403: "Access to the OpenAI request was denied. Check the project's permissions and the server's network policy.",
                    404: "GPT-6.2 Sol is unavailable for this OpenAI project.",
                    407: "The configured proxy requires authentication to reach OpenAI.",
                    429: "The OpenAI project reached its rate or credit limit. Check API billing and try again."}
        error.close()
        raise ModelUnavailable(messages.get(error.code, f"OpenAI could not generate the draft (HTTP {error.code}).")) from error
    except (OSError, HTTPException) as error:
        raise ModelUnavailable(connection_message(error)) from error
    except ValueError as error:
        raise InvalidDraft("OpenAI returned an unreadable response. Generate the draft again.") from error
    if not isinstance(result, dict) or result.get("status") != "completed":
        raise InvalidDraft("OpenAI did not complete the draft. Generate it again.")
    try:
        text = "".join(part["text"] for entry in result["output"] if entry["type"] == "message"
                       for part in entry["content"] if part["type"] == "output_text")
        return response_type.model_validate_json(text)
    except (KeyError, TypeError, ValidationError) as error:
        raise InvalidDraft("OpenAI returned an incomplete or invalid note. Generate the draft again.") from error
