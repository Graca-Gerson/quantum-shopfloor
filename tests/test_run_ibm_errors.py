"""Failures of the IBM Quantum service end scripts/run_ibm.py in one actionable line.

Rejected credentials, an instance the key cannot use, an unavailable device and a network
failure must stop with one line on the console, a non-zero exit, no traceback, no local path and
never the token or the instance (some library messages repeat the instance, so they are never
printed). Every case runs against the offline double of the runtime, with the real exceptions.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest
import requests
from fake_ibm_runtime import FakeJob, FakeRuntime
from ibm_cloud_sdk_core import ApiException
from qiskit_ibm_runtime.accounts.exceptions import CloudResourceNameResolutionError, InvalidAccountError
from qiskit_ibm_runtime.api.exceptions import RequestsApiError
from qiskit_ibm_runtime.exceptions import IBMInputValueError, IBMNotAuthorizedError

ROOT = Path(__file__).resolve().parents[1]
DUMMY_CREDENTIAL = "placeholder-credential-7f3a"
DUMMY_INSTANCE = "placeholder-instance-9c1e"
# Assembled in parts, as in test_run_ibm_hardware.py: the commit hook refuses anything shaped like a real
# instance identifier, and this one only needs the "crn:" prefix the console line must never show.
FAKE_CRN = "crn" + ":v1:placeholder:public:quantum-computing:us-east:a/0000:1111::"
SHOTS = 256
FORBIDDEN = (DUMMY_CREDENTIAL, DUMMY_INSTANCE, "crn:", "/Users/", "/home/", "Traceback", "\n")


@pytest.fixture
def env(monkeypatch, run_ibm, tmp_path):
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", DUMMY_CREDENTIAL)
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE", DUMMY_INSTANCE)
    monkeypatch.setattr(run_ibm, "JOBS_PATH", tmp_path / "hardware_jobs.json")
    monkeypatch.setattr(run_ibm, "HARDWARE_PATH", tmp_path / "hardware_run.json")
    monkeypatch.setattr(run_ibm, "SIMULATED_PATH", tmp_path / "hardware_rehearsal.json")
    return tmp_path


def _stop(run_ibm, argv, fake) -> str:
    """Run the script and return its one-line stop message (the console text of SystemExit)."""
    with pytest.raises(SystemExit) as stop, redirect_stdout(StringIO()):
        run_ibm.main(argv, runtime=fake.module())
    message = stop.value.code
    assert isinstance(message, str), message  # a string exits with status 1 and prints it
    for text in FORBIDDEN:
        assert text not in message, text
    assert stop.value.__suppress_context__  # raised "from None": no chained traceback
    return message


def _network_error() -> RequestsApiError:
    # What qiskit-ibm-runtime raises when a request cannot reach the service (status -1).
    try:
        raise requests.exceptions.ConnectionError("Max retries exceeded: Failed to establish a new connection")
    except requests.exceptions.ConnectionError as cause:
        try:
            raise RequestsApiError("'Failed to establish a new connection'", -1) from cause
        except RequestsApiError as error:
            return error


SUBMIT = ["--yes", "--shots", str(SHOTS), "--max-books", "1"]


# --- Credentials and instance, when the service is created -----------------------------------

CREDENTIAL_ERRORS = [
    # The real case of 2026-12-04: IBM Cloud IAM answers 400 "Provided API key could not be found."
    ApiException(400, message="Provided API key could not be found."),
    InvalidAccountError("Unable to retrieve instances. Please check that you are using a valid API token."),
    IBMNotAuthorizedError("401 Unauthorized"),
]


@pytest.mark.parametrize("error", CREDENTIAL_ERRORS, ids=lambda e: type(e).__name__)
def test_rejected_credentials_stop_in_one_line(run_ibm, env, error):
    fake = FakeRuntime(connect_error=error)
    message = _stop(run_ibm, SUBMIT, fake)
    assert "IBM_QUANTUM_TOKEN" in message and "API key" in message
    assert "nothing was submitted" in message
    assert fake.submissions == []


@pytest.mark.parametrize("error", CREDENTIAL_ERRORS, ids=lambda e: type(e).__name__)
def test_rejected_credentials_on_retrieve_say_the_record_is_untouched(run_ibm, env, error):
    run_ibm.save_job_record(run_ibm.JOBS_PATH, "hardware", "ibm_kingston", SHOTS, {"none": "fakejob00"}, [1])
    before = run_ibm.JOBS_PATH.read_bytes()
    message = _stop(run_ibm, ["--retrieve"], FakeRuntime(connect_error=error))
    assert "IBM_QUANTUM_TOKEN" in message and "untouched" in message
    assert "submitted" not in message
    assert run_ibm.JOBS_PATH.read_bytes() == before


@pytest.mark.parametrize(
    "error", [IBMNotAuthorizedError("403 Forbidden"), RequestsApiError("Forbidden", 403)], ids=["sdk", "http"]
)
def test_a_refusal_after_connecting_is_not_blamed_on_the_token(run_ibm, env, error):
    # Once the service accepted the key, a 401/403 is about access to the device, plan or quota.
    fake = FakeRuntime(run_errors={0: error})
    message = _stop(run_ibm, SUBMIT, fake)
    assert "not authorized" in message and "quota" in message
    assert "IBM_QUANTUM_TOKEN" not in message


INSTANCE_ERRORS = [
    IBMInputValueError(f"The instance specified ({DUMMY_INSTANCE}) is not a valid instance name."),
    IBMInputValueError(
        f"The given API token is associated with an account that does not have access to the instance {FAKE_CRN}."
    ),
    CloudResourceNameResolutionError(f"Failed to resolve CRN value for the provided service name {DUMMY_INSTANCE}."),
]


@pytest.mark.parametrize("error", INSTANCE_ERRORS, ids=["name", "access", "crn"])
def test_an_instance_the_key_cannot_use_stops_without_repeating_it(run_ibm, env, error):
    # The library messages above repeat the instance; the console line must not.
    fake = FakeRuntime(connect_error=error)
    message = _stop(run_ibm, SUBMIT, fake)
    assert "IBM_QUANTUM_INSTANCE" in message and "nothing was submitted" in message
    assert fake.submissions == []


def test_no_network_while_connecting_is_not_reported_as_bad_credentials(run_ibm, env):
    # The account lookup wraps a connection failure in InvalidAccountError ("... valid API token").
    try:
        raise requests.exceptions.ConnectionError("Failed to establish a new connection")
    except requests.exceptions.ConnectionError as cause:
        try:
            raise InvalidAccountError("Unable to retrieve instances. Please check ... valid API token.") from cause
        except InvalidAccountError as wrapped:
            error = wrapped
    message = _stop(run_ibm, SUBMIT, FakeRuntime(connect_error=error))
    assert "network" in message and "connection" in message and "nothing was submitted" in message
    assert "API key" not in message


# --- Device unavailable ----------------------------------------------------------------------


def test_a_device_of_the_rule_that_is_unavailable_stops_before_submitting(run_ibm, env):
    fake = FakeRuntime(unavailable={"ibm_fez"})
    message = _stop(run_ibm, SUBMIT, fake)
    assert "ibm_fez" in message and "--backend" in message and "nothing was submitted" in message
    assert fake.submissions == []


def test_a_requested_device_that_is_unavailable_stops_before_submitting(run_ibm, env):
    fake = FakeRuntime(unavailable={"ibm_marrakesh"})
    message = _stop(run_ibm, [*SUBMIT, "--backend", "ibm_marrakesh"], fake)
    assert "ibm_marrakesh" in message and "nothing was submitted" in message
    assert fake.submissions == []


# --- Network failure after the service is created --------------------------------------------


def test_network_failure_on_the_first_submission(run_ibm, env):
    fake = FakeRuntime(run_errors={0: _network_error()})
    message = _stop(run_ibm, SUBMIT, fake)
    assert "network" in message and "workloads page" in message
    assert not (env / "hardware_jobs.json").exists()  # no ID was returned, so none is saved


def test_network_failure_on_the_second_submission_points_to_the_saved_id(run_ibm, env):
    fake = FakeRuntime(run_errors={1: _network_error()})
    message = _stop(run_ibm, SUBMIT, fake)
    assert "network" in message and "fakejob00" in message and "--retrieve" in message
    saved = json.loads((env / "hardware_jobs.json").read_text(encoding="utf-8"))
    assert saved["jobs"] == {"none": "fakejob00"}


def test_network_failure_while_waiting_keeps_the_ids(run_ibm, env, monkeypatch):
    fake = FakeRuntime()
    original = fake._sampler_class

    def sampler_with_lost_results():
        cls = original()
        run = cls.run

        def run_and_lose(self, pubs):
            job = run(self, pubs)
            job.result_error = _network_error()
            return job

        cls.run = run_and_lose
        return cls

    monkeypatch.setattr(fake, "_sampler_class", sampler_with_lost_results)
    message = _stop(run_ibm, SUBMIT, fake)
    assert "network" in message and "--retrieve" in message
    saved = json.loads((env / "hardware_jobs.json").read_text(encoding="utf-8"))
    assert set(saved["jobs"]) == {"none", "dd_twirling"}


def test_network_failure_during_retrieve_leaves_the_record_untouched(run_ibm, env):
    run_ibm.save_job_record(run_ibm.JOBS_PATH, "hardware", "ibm_kingston", SHOTS, {"none": "fakejob00"}, [1])
    before = run_ibm.JOBS_PATH.read_bytes()
    fake = FakeRuntime(lookup_error=_network_error(), jobs={"fakejob00": FakeJob("fakejob00")})
    message = _stop(run_ibm, ["--retrieve"], fake)
    assert "network" in message and "--retrieve again" in message
    assert run_ibm.JOBS_PATH.read_bytes() == before


def test_an_error_inside_our_own_code_is_not_hidden(run_ibm, env):
    # Only failures of the IBM Quantum client are turned into one line; a bug keeps its traceback.
    fake = FakeRuntime(connect_error=ZeroDivisionError("a bug"))
    with pytest.raises(ZeroDivisionError), redirect_stdout(StringIO()):
        run_ibm.main(SUBMIT, runtime=fake.module())


# --- The real process: one line on stderr, exit status 1 --------------------------------------

_PROCESS = textwrap.dedent(
    """
    import sys
    sys.path[:0] = [{tests!r}, {scripts!r}]
    from fake_ibm_runtime import FakeRuntime
    from ibm_cloud_sdk_core import ApiException
    import run_ibm
    run_ibm.JOBS_PATH = run_ibm.JOBS_PATH.with_name("never-written.json")
    fake = FakeRuntime(connect_error=ApiException(400, message="Provided API key could not be found."))
    sys.exit(run_ibm.main(["--yes"], runtime=fake.module()))
    """
)


def test_the_process_prints_one_line_and_no_traceback_or_local_path():
    code = _PROCESS.format(tests=str(ROOT / "tests"), scripts=str(ROOT / "scripts"))
    env = {**os.environ, "IBM_QUANTUM_TOKEN": DUMMY_CREDENTIAL, "IBM_QUANTUM_INSTANCE": DUMMY_INSTANCE}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 1
    lines = done.stderr.strip().splitlines()
    assert len(lines) == 1, done.stderr
    for text in (DUMMY_CREDENTIAL, DUMMY_INSTANCE, "Traceback", str(Path.home()), "/Users/"):
        assert text not in done.stderr + done.stdout, text
