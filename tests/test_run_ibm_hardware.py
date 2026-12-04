"""Hardware mode and --retrieve of scripts/run_ibm.py, against an offline double of the runtime.

The double (tests/fake_ibm_runtime.py) replaces only what would reach IBM; backends, options,
result containers and exceptions are the real ones. The suite-wide guard in conftest.py makes
any network access fail, and the credentials set here are dummy strings whose only purpose is
to prove that they never reach a file or the console.
"""

from __future__ import annotations

import copy
import json
import os
import re
import socket
import subprocess
import sys
import urllib.request
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from conftest import NetworkBlockedError
from fake_ibm_runtime import FakeRuntime

from src import order_book, qaoa, qubo

ROOT = Path(__file__).resolve().parents[1]
DUMMY_CREDENTIAL = "placeholder-credential-7f3a"  # not shaped like any real token
DUMMY_INSTANCE = "placeholder-instance-9c1e"  # not shaped like a real instance identifier
SHOTS = 512
N_BOOKS = 2  # the showcase and one more: enough to check order and content, quick to transpile


def _run(run_ibm, argv: list[str], runtime) -> tuple[int, str]:
    out = StringIO()
    with redirect_stdout(out):
        status = run_ibm.main(argv, runtime=runtime)
    return status, out.getvalue()


@pytest.fixture(scope="module")
def submitted(run_ibm, tmp_path_factory):
    """One hardware submission through the double, shared by the tests that inspect it."""
    tmp = tmp_path_factory.mktemp("hardware")
    fake = FakeRuntime()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("IBM_QUANTUM_TOKEN", DUMMY_CREDENTIAL)
        patch.setenv("IBM_QUANTUM_INSTANCE", DUMMY_INSTANCE)
        _redirect_outputs(patch, run_ibm, tmp)
        argv = ["--yes", "--shots", str(SHOTS), "--max-books", str(N_BOOKS), "--output", str(tmp / "run.json")]
        status, stdout = _run(run_ibm, argv, fake.module())
    return {
        "fake": fake,
        "status": status,
        "stdout": stdout,
        "jobs": tmp / "hardware_jobs.json",
        "report": tmp / "run.json",
    }


def _redirect_outputs(patch, run_ibm, folder: Path) -> None:
    # Every file the script can write goes to a temporary folder, even on a code path that a
    # test did not expect to reach (a broken confirmation would otherwise write into results/).
    patch.setattr(run_ibm, "JOBS_PATH", folder / "hardware_jobs.json")
    patch.setattr(run_ibm, "HARDWARE_PATH", folder / "hardware_run.json")
    patch.setattr(run_ibm, "SIMULATED_PATH", folder / "hardware_rehearsal.json")


@pytest.fixture
def credentials(monkeypatch, run_ibm, tmp_path):
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", DUMMY_CREDENTIAL)
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE", DUMMY_INSTANCE)
    _redirect_outputs(monkeypatch, run_ibm, tmp_path)
    return tmp_path


def test_no_test_writes_into_the_results_folder(run_ibm, credentials, monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    _run(run_ibm, ["--shots", "64", "--max-books", "1"], FakeRuntime().module())  # no --output given
    assert (credentials / "hardware_run.json").exists() and (credentials / "hardware_jobs.json").exists()


# --- (f) No test can reach the network ------------------------------------------------------


def test_the_suite_blocks_remote_connections_and_lookups() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("192.0.2.1", 443), timeout=1)  # TEST-NET-1, never routable
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("quantum.cloud.ibm.com", 443)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkBlockedError):  # the connect guard itself, without a name lookup
            sock.connect(("192.0.2.1", 443))
    finally:
        sock.close()
    with pytest.raises(Exception, match="network access|host name lookup"):
        urllib.request.urlopen("https://quantum.cloud.ibm.com", timeout=1)


def test_loopback_stays_available_for_local_processes() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.create_connection(server.getsockname(), timeout=1)
    client.close()
    server.close()


# --- (a) Only the primary p = 1 QAOA is sent, with and without mitigation --------------------


def test_hardware_mode_submits_two_jobs_on_the_backend_chosen_by_the_rule(submitted) -> None:
    fake = submitted["fake"]
    assert submitted["status"] == 0
    assert fake.backend_requests == ["ibm_kingston", "ibm_fez", "ibm_marrakesh"]  # all three are compared
    # Same pre-registered rule as the fake backend; on these snapshots it picks Kingston.
    assert [s.backend_name for s in fake.submissions] == ["fake_kingston", "fake_kingston"]
    assert len(fake.service_kwargs) == 1


def test_only_the_primary_p1_circuits_with_the_ideal_angles_are_sent(submitted) -> None:
    # Expected circuits rebuilt here from the ideal results file, independently of the script.
    ideal = json.loads((ROOT / "results" / "qaoa_ideal.json").read_text(encoding="utf-8"))
    assert ideal["analysis"] == "primary (pre-registered)" and ideal["chosen_p"] == 1
    showcase = order_book.load_results()["showcase"]["index"]
    indices = qaoa.noisy_book_indices(showcase)[:N_BOOKS]
    books = order_book.sample_books(order_book.build_context(), n_books=qaoa.N_IDEAL_BOOKS)
    backend = qaoa.load_fake_backend("FakeKingston")
    expected = []
    for index in indices:
        problem = qaoa.prepare(qubo.from_book(books[index]))
        params = np.array(ideal["books"][index]["by_p"]["1"]["params"], dtype=float)
        assert params.size == 2  # one gamma and one beta: p = 1
        expected.append(qaoa.transpile_for(qaoa.bind_parameters(qaoa.build_circuit(problem, 1), params), backend))
    for submission in submitted["fake"].submissions:
        assert len(submission.circuits) == N_BOOKS
        for sent, wanted in zip(submission.circuits, expected, strict=True):
            assert not sent.parameters  # fully bound
            assert sent == wanted


def test_the_two_jobs_differ_only_in_the_mitigation_options(submitted) -> None:
    from qiskit_ibm_runtime.options.utils import Unset

    plain, mitigated = (s.options for s in submitted["fake"].submissions)
    assert plain.default_shots == mitigated.default_shots == SHOTS
    assert plain.dynamical_decoupling.enable is Unset and plain.twirling.enable_gates is Unset
    assert mitigated.dynamical_decoupling.enable is True and mitigated.dynamical_decoupling.sequence_type == "XY4"
    assert mitigated.twirling.enable_gates is True and mitigated.twirling.enable_measure is True
    # The simulator seed belongs to the rehearsal only; real hardware is not seeded.
    assert plain.simulator.seed_simulator is Unset and mitigated.simulator.seed_simulator is Unset


# --- (b) The job record keeps the evidence and nothing that identifies the account -----------


def test_job_record_has_the_expected_format(submitted) -> None:
    record = json.loads(submitted["jobs"].read_text(encoding="utf-8"))
    assert set(record) == {
        "mode",
        "backend",
        "shots",
        "submitted_utc",
        "jobs",
        "book_indices",
        "p",
        "circuits",
        "backend_candidates",
        "estimated_quantum_seconds",
    }
    assert record["mode"] == "hardware" and record["backend"] == "fake_kingston"
    assert record["jobs"] == {"none": "fakejob00", "dd_twirling": "fakejob01"}
    assert record["shots"] == SHOTS and record["p"] == 1 and record["book_indices"] == [1, 0]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["submitted_utc"])
    assert [c["index"] for c in record["circuits"]] == [1, 0]
    for cost in record["circuits"]:
        assert set(cost) == {"index", "depth", "two_qubit_gates", "initial_layout"}
        assert cost["two_qubit_gates"] > 0 and len(cost["initial_layout"]) == 11
    assert set(record["backend_candidates"]) == {"ibm_kingston", "ibm_fez", "ibm_marrakesh"}
    assert record["estimated_quantum_seconds"] > 0


def test_credentials_never_reach_the_record_the_report_or_the_console(submitted) -> None:
    # The dummy credentials did reach the service constructor, so their absence below is meaningful.
    assert submitted["fake"].service_kwargs == [
        {"channel": "ibm_quantum_platform", "token": DUMMY_CREDENTIAL, "instance": DUMMY_INSTANCE}
    ]
    texts = {
        "job record": submitted["jobs"].read_text(encoding="utf-8"),
        "report": submitted["report"].read_text(encoding="utf-8"),
        "console": submitted["stdout"],
    }
    for where, text in texts.items():
        for secret in (DUMMY_CREDENTIAL, DUMMY_INSTANCE, "crn:", "token", "instance"):
            assert secret not in text.lower(), (where, secret)
    assert "fakejob00" in submitted["stdout"] and "fakejob01" in submitted["stdout"]  # IDs are evidence


def test_hardware_report_is_built_from_the_submitted_jobs(submitted) -> None:
    report = json.loads(submitted["report"].read_text(encoding="utf-8"))
    assert report["mode"] == "hardware" and report["p"] == 1 and report["objective"] == "expected energy"
    assert [r["job_id"] for r in report["runs"]] == ["fakejob00", "fakejob01"]
    for run in report["runs"]:
        assert [b["index"] for b in run["books"]] == [1, 0]
        assert all(sum(b["counts"].values()) == SHOTS for b in run["books"])
    assert report["verdict"] in {"success", "partial success", "failure"}


def test_a_job_that_fails_after_submission_stops_cleanly_and_keeps_the_ids(run_ibm, credentials) -> None:
    fake = FakeRuntime(submit_status="ERROR")
    argv = ["--yes", "--shots", "64", "--max-books", "1", "--output", str(credentials / "run.json")]
    with pytest.raises(SystemExit) as stop:
        _run(run_ibm, argv, fake.module())
    message = str(stop.value.code)
    assert "fakejob00" in message and "ERROR" in message and "--retrieve" in message
    record = json.loads(run_ibm.JOBS_PATH.read_text(encoding="utf-8"))
    assert record["jobs"] == {"none": "fakejob00", "dd_twirling": "fakejob01"}
    assert not (credentials / "run.json").exists()


# --- Order of the hardware steps: quota, record lock, confirmation, record after each job ------


def test_each_job_id_is_saved_before_the_next_job_is_sent(run_ibm, credentials) -> None:
    fake = FakeRuntime(watch_path=credentials / "hardware_jobs.json")
    _run(
        run_ibm, ["--yes", "--shots", "64", "--max-books", "1", "--output", str(credentials / "r.json")], fake.module()
    )
    before_first, before_second = fake.record_at_submission
    assert before_first is None  # nothing recorded before the first job
    assert before_second["jobs"] == {"none": "fakejob00"}  # the first ID is on disk before the second job


def _no_prompt(prompt: str = "") -> str:
    raise AssertionError("the confirmation must not be asked at this point")


def test_quota_is_checked_before_the_record_lock_and_before_asking(run_ibm, credentials, monkeypatch) -> None:
    _write_record(run_ibm, {"none": "earlier"})  # the lock would also refuse: the quota must speak first
    monkeypatch.setattr(run_ibm, "QUOTA_SECONDS", 1.0)
    monkeypatch.setattr("builtins.input", _no_prompt)
    fake = FakeRuntime()
    with pytest.raises(SystemExit, match="exceeds the 1 s quota"):
        _run(run_ibm, ["--shots", "64", "--max-books", "1"], fake.module())
    assert fake.submissions == []


def test_an_earlier_record_stops_the_run_before_asking(run_ibm, credentials, monkeypatch) -> None:
    _write_record(run_ibm, {"none": "earlier"})
    monkeypatch.setattr("builtins.input", _no_prompt)
    fake = FakeRuntime()
    with pytest.raises(SystemExit, match="already exists"):
        _run(run_ibm, ["--shots", "64", "--max-books", "1"], fake.module())
    assert fake.submissions == []
    assert json.loads(run_ibm.JOBS_PATH.read_text(encoding="utf-8"))["jobs"] == {"none": "earlier"}  # kept


def test_declining_the_confirmation_submits_nothing(run_ibm, credentials, monkeypatch) -> None:
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or "no")
    fake = FakeRuntime()
    status, stdout = _run(run_ibm, ["--shots", "64", "--max-books", "1"], fake.module())
    assert status == 1 and "not submitted" in stdout and len(prompts) == 1
    assert fake.submissions == [] and not run_ibm.JOBS_PATH.exists()


def test_typing_yes_submits(run_ibm, credentials, monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": " YES ")
    fake = FakeRuntime()
    status, _ = _run(
        run_ibm, ["--shots", "64", "--max-books", "1", "--output", str(credentials / "r.json")], fake.module()
    )
    assert status == 0 and len(fake.submissions) == 2


# --- (c) --retrieve rebuilds the report from the saved IDs -----------------------------------


def test_retrieve_rebuilds_the_same_report_without_submitting_or_transpiling(run_ibm, submitted, monkeypatch, tmp_path):
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", DUMMY_CREDENTIAL)
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE", DUMMY_INSTANCE)
    _redirect_outputs(monkeypatch, run_ibm, tmp_path)
    monkeypatch.setattr(run_ibm, "JOBS_PATH", submitted["jobs"])
    fake = FakeRuntime(jobs=copy.deepcopy(submitted["fake"].jobs))
    output = tmp_path / "retrieved.json"
    status, stdout = _run(run_ibm, ["--retrieve", "--output", str(output)], fake.module())
    assert status == 0 and "verdict" in stdout
    assert fake.submissions == [] and fake.backend_requests == []  # nothing sent, no backend fetched
    retrieved = json.loads(output.read_text(encoding="utf-8"))
    original = json.loads(submitted["report"].read_text(encoding="utf-8"))
    retrieved.pop("date_utc")
    original.pop("date_utc")
    assert retrieved == original


# --- (d) --retrieve explains every unhappy case, without a traceback -------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("QUEUED", r"fakejob00 \(none\) is still QUEUED.*--retrieve again later"),
        ("RUNNING", r"fakejob00 \(none\) is still RUNNING.*--retrieve again later"),
        ("ERROR", r"fakejob00 \(none\) ended with status ERROR: calibration drift"),
        ("CANCELLED", r"fakejob00 \(none\) ended with status CANCELLED"),
    ],
)
def test_retrieve_reports_jobs_that_are_not_done(run_ibm, credentials, status, expected) -> None:
    _write_record(run_ibm, {"none": "fakejob00"})
    job = _job("fakejob00", status, error="calibration drift" if status == "ERROR" else None)
    fake = FakeRuntime(jobs={"fakejob00": job})
    with pytest.raises(SystemExit) as stop:
        _run(run_ibm, ["--retrieve", "--output", str(credentials / "run.json")], fake.module())
    assert isinstance(stop.value.code, str)  # a message, printed by Python without a traceback
    assert re.search(expected, stop.value.code)
    assert job.result_calls == 0  # never wait on (or fetch) a job that is not done
    assert not (credentials / "run.json").exists()


def test_retrieve_reports_an_unknown_job_id(run_ibm, credentials) -> None:
    _write_record(run_ibm, {"none": "doesnotexist"})
    with pytest.raises(SystemExit) as stop:
        _run(run_ibm, ["--retrieve", "--output", str(credentials / "run.json")], FakeRuntime().module())
    assert isinstance(stop.value.code, str)
    assert re.search(r"doesnotexist \(none\) was not found", stop.value.code)


def test_retrieve_without_a_job_record_says_what_to_do(run_ibm, credentials) -> None:
    fake = FakeRuntime()
    with pytest.raises(SystemExit) as stop:
        _run(run_ibm, ["--retrieve"], fake.module())
    assert isinstance(stop.value.code, str) and "no job record" in stop.value.code


def test_retrieve_refuses_a_record_whose_books_do_not_match_the_plan(run_ibm, credentials) -> None:
    run_ibm.save_job_record(run_ibm.JOBS_PATH, "hardware", "ibm_kingston", 64, {"none": "fakejob00"}, [0], [], {}, 1.0)
    fake = FakeRuntime(jobs={"fakejob00": _job("fakejob00", "DONE")})
    with pytest.raises(SystemExit, match="book order does not match"):
        _run(run_ibm, ["--retrieve"], fake.module())
    assert fake.jobs["fakejob00"].result_calls == 0


def test_plan_refuses_ideal_results_that_chose_a_depth_other_than_1(run_ibm, tmp_path) -> None:
    ideal = json.loads((ROOT / "results" / "qaoa_ideal.json").read_text(encoding="utf-8"))
    ideal["chosen_p"] = 2
    path = tmp_path / "ideal_p2.json"
    path.write_text(json.dumps(ideal), encoding="utf-8")
    with pytest.raises(ValueError, match="p = 2"):
        run_ibm.load_plan(path)


# --- (e) Missing credentials stop early, before any service is created -----------------------


@pytest.mark.parametrize("argv", [["--yes"], ["--retrieve"]])
@pytest.mark.parametrize(
    ("present", "missing"),
    [
        ({}, "IBM_QUANTUM_TOKEN and IBM_QUANTUM_INSTANCE"),
        ({"IBM_QUANTUM_TOKEN": DUMMY_CREDENTIAL}, "IBM_QUANTUM_INSTANCE"),
    ],
)
def test_missing_credentials_stop_before_any_service_or_submission(run_ibm, monkeypatch, argv, present, missing):
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    monkeypatch.delenv("IBM_QUANTUM_INSTANCE", raising=False)
    for name, value in present.items():
        monkeypatch.setenv(name, value)
    fake = FakeRuntime()
    with pytest.raises(SystemExit) as stop:
        _run(run_ibm, argv, fake.module())
    assert stop.value.code == f"set {missing} in the environment (see .env.example)"
    assert fake.service_kwargs == [] and fake.submissions == []


def test_missing_credentials_print_one_line_and_no_traceback() -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("IBM_QUANTUM_")}
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_ibm.py"), "--retrieve"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert done.stderr.strip() == "set IBM_QUANTUM_TOKEN and IBM_QUANTUM_INSTANCE in the environment (see .env.example)"


# --- Helpers ---------------------------------------------------------------------------------


def _write_record(run_ibm, jobs: dict[str, str]) -> None:
    run_ibm.save_job_record(
        run_ibm.JOBS_PATH,
        "hardware",
        "ibm_kingston",
        64,
        jobs,
        [1],
        [{"index": 1, "depth": 300, "two_qubit_gates": 194, "initial_layout": list(range(11))}],
        {},
        10.0,
    )


def _job(job_id: str, status: str, error: str | None = None):
    from fake_ibm_runtime import FakeJob

    return FakeJob(job_id_value=job_id, status_value=status, error=error)


# --- Review follow-ups --------------------------------------------------------------------------


def test_final_states_match_the_installed_runtime(run_ibm) -> None:
    from fake_ibm_runtime import FINAL_STATES
    from qiskit_ibm_runtime.runtime_job_v2 import RuntimeJobV2

    assert run_ibm.FINAL_JOB_STATES == RuntimeJobV2.JOB_FINAL_STATES == FINAL_STATES


def test_a_service_error_message_never_prints_an_instance_identifier(run_ibm, credentials) -> None:
    _write_record(run_ibm, {"none": "fakejob00"})
    # Assembled from parts: the repository's secret scan rejects a literal instance identifier.
    leak = "failed for " + "crn" + ":v1:bluemix:public:quantum-computing:us-east:a/abc123:def456:: quota"
    fake = FakeRuntime(jobs={"fakejob00": _job("fakejob00", "ERROR", error=leak)})
    with pytest.raises(SystemExit) as stop:
        _run(run_ibm, ["--retrieve", "--output", str(credentials / "run.json")], fake.module())
    assert "crn:" not in stop.value.code and "abc123" not in stop.value.code
    assert "fakejob00 (none) ended with status ERROR" in stop.value.code


def test_reports_carry_the_submission_time_of_the_jobs(run_ibm, submitted, monkeypatch, tmp_path) -> None:
    record = json.loads(submitted["jobs"].read_text(encoding="utf-8"))
    report = json.loads(submitted["report"].read_text(encoding="utf-8"))
    assert report["submitted_utc"] == record["submitted_utc"]
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", DUMMY_CREDENTIAL)
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE", DUMMY_INSTANCE)
    _redirect_outputs(monkeypatch, run_ibm, tmp_path)
    monkeypatch.setattr(run_ibm, "JOBS_PATH", submitted["jobs"])
    fake = FakeRuntime(jobs=copy.deepcopy(submitted["fake"].jobs))
    _run(run_ibm, ["--retrieve", "--output", str(tmp_path / "again.json")], fake.module())
    again = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
    assert again["submitted_utc"] == record["submitted_utc"]  # evidence: when it ran, not when it was fetched


# --- (g) what the screen recording of S2 shows ------------------------------------------------


def test_console_summary_names_backend_jobs_and_measured_numbers(run_ibm, submitted) -> None:
    report = json.loads(submitted["report"].read_text(encoding="utf-8"))
    lines = run_ibm.console_summary(report)
    assert lines[0].startswith(f"backend {report['backend']}, {SHOTS} shots")
    for run in report["runs"]:
        line = next(text for text in lines if text.strip().startswith(run["setting"] + ":"))
        assert run["job_id"] in line
        assert f"median P(optimum) {100 * run['median_p_optimum']:.2f} %" in line
        assert f"uniform {100 * qaoa.UNIFORM_P_OPTIMUM:.2f} %" in line
    assert lines[-1] == f"verdict (noisy-layer table, without mitigation): {report['verdict']}"


def test_submission_and_retrieve_print_the_same_summary(run_ibm, submitted, monkeypatch, tmp_path) -> None:
    report = json.loads(submitted["report"].read_text(encoding="utf-8"))
    for line in run_ibm.console_summary(report)[1:]:  # the backend line carries no date: same in both
        assert line in submitted["stdout"]
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", DUMMY_CREDENTIAL)
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE", DUMMY_INSTANCE)
    _redirect_outputs(monkeypatch, run_ibm, tmp_path)
    monkeypatch.setattr(run_ibm, "JOBS_PATH", submitted["jobs"])
    fake = FakeRuntime(jobs=copy.deepcopy(submitted["fake"].jobs))
    status, stdout = _run(run_ibm, ["--retrieve", "--output", str(tmp_path / "r.json")], fake.module())
    assert status == 0
    for line in run_ibm.console_summary(report)[1:]:
        assert line in stdout
    for secret in (DUMMY_CREDENTIAL, DUMMY_INSTANCE, "crn:"):
        assert secret not in stdout


def test_ctrl_c_while_waiting_stops_in_one_line_and_keeps_the_ids(run_ibm, credentials, monkeypatch) -> None:
    # A long queue on camera: Gerson presses Ctrl-C after the IDs are saved. No traceback (it
    # would show local paths); one line that points to --retrieve; the record keeps both IDs.
    import fake_ibm_runtime

    def interrupted(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(fake_ibm_runtime.FakeJob, "result", interrupted)
    argv = ["--yes", "--shots", "64", "--max-books", "1", "--output", str(credentials / "run.json")]
    try:
        _run(run_ibm, argv, FakeRuntime().module())
    except KeyboardInterrupt:
        # Caught here so an unhandled Ctrl-C fails this test instead of aborting the whole session.
        pytest.fail("Ctrl-C escaped the script: the terminal would show a traceback")
    except SystemExit as stop:
        message = str(stop.code)
    else:
        pytest.fail("the script returned normally after Ctrl-C")
    assert "\n" not in message and "--retrieve" in message and run_ibm.JOBS_PATH.name in message
    record = json.loads(run_ibm.JOBS_PATH.read_text(encoding="utf-8"))
    assert sorted(record["jobs"]) == sorted(run_ibm.MITIGATION_SETTINGS)
    assert not (credentials / "run.json").exists()


def _interrupt_outcome(run_ibm, argv, runtime) -> str:
    """Run the script and return the one-line stop message; an escaped Ctrl-C fails the test."""
    try:
        _run(run_ibm, argv, runtime)
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C escaped the script: the terminal would show a traceback")
    except SystemExit as stop:
        return str(stop.code)
    pytest.fail("the script returned normally after Ctrl-C")


def test_ctrl_c_at_the_confirmation_prompt_stops_in_one_line_and_submits_nothing(
    run_ibm, credentials, monkeypatch
) -> None:
    def interrupted(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)
    fake = FakeRuntime()
    message = _interrupt_outcome(run_ibm, ["--shots", "64", "--max-books", "1"], fake.module())
    assert "\n" not in message and "not submitted" in message
    assert fake.submissions == [] and not run_ibm.JOBS_PATH.exists()


def test_ctrl_c_between_the_two_submissions_keeps_the_first_id(run_ibm, credentials) -> None:
    # The worst moment on camera: the first job is already sent and its ID saved.
    fake = FakeRuntime()
    module = fake.module()
    original = module.SamplerV2

    class InterruptedSecondRun(original):
        def run(self, pubs):
            if len(fake.submissions) == 1:
                raise KeyboardInterrupt
            return super().run(pubs)

    module.SamplerV2 = InterruptedSecondRun
    argv = ["--yes", "--shots", "64", "--max-books", "1", "--output", str(credentials / "run.json")]
    message = _interrupt_outcome(run_ibm, argv, module)
    assert "\n" not in message and "--retrieve" in message and run_ibm.JOBS_PATH.name in message
    record = json.loads(run_ibm.JOBS_PATH.read_text(encoding="utf-8"))
    assert list(record["jobs"]) == [next(iter(run_ibm.MITIGATION_SETTINGS))]
    assert len(fake.submissions) == 1


# --- (e) every file the script writes keeps to the allowed fields -----------------------------


def test_record_and_reports_written_by_the_script_keep_to_the_allowed_fields(
    run_ibm, submitted, monkeypatch, tmp_path
) -> None:
    from tests import hardware_allowlist as allow

    record = json.loads(submitted["jobs"].read_text(encoding="utf-8"))
    report = json.loads(submitted["report"].read_text(encoding="utf-8"))
    assert allow.unexpected(record, allow.JOB_RECORD) == set()
    assert allow.unexpected(report, allow.REPORT) == set()
    # The report rebuilt by --retrieve, too.
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", DUMMY_CREDENTIAL)
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE", DUMMY_INSTANCE)
    _redirect_outputs(monkeypatch, run_ibm, tmp_path)
    monkeypatch.setattr(run_ibm, "JOBS_PATH", submitted["jobs"])
    output = tmp_path / "retrieved.json"
    status, _ = _run(
        run_ibm,
        ["--retrieve", "--output", str(output)],
        FakeRuntime(jobs=copy.deepcopy(submitted["fake"].jobs)).module(),
    )
    assert status == 0
    assert allow.unexpected(json.loads(output.read_text(encoding="utf-8")), allow.REPORT) == set()
