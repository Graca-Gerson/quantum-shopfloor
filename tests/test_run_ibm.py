"""Tests for the real-hardware script (scripts/run_ibm.py), using only its --simulate mode.

No test reaches IBM: the hardware path is checked up to the point where it needs credentials.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run_ibm():
    spec = importlib.util.spec_from_file_location("run_ibm", ROOT / "scripts" / "run_ibm.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_only_the_primary_p1_qaoa_goes_to_hardware(run_ibm, tmp_path) -> None:
    plan = run_ibm.load_plan()
    assert plan["p"] == 1 and plan["objective"] == "expected energy"
    assert plan["book_indices"] == [1, 0, 2, 3, 4, 5]
    assert all(len(params) == 2 for params in plan["params"].values())
    cvar = json.loads((ROOT / "results" / "qaoa_cvar_ideal.json").read_text(encoding="utf-8"))
    path = tmp_path / "cvar.json"
    path.write_text(json.dumps(cvar), encoding="utf-8")
    with pytest.raises(ValueError, match="primary"):
        run_ibm.load_plan(path)


def test_estimate_is_conservative_and_fits_the_quota(run_ibm) -> None:
    from src import qaoa

    backend = qaoa.load_fake_backend("FakeKingston")
    circuits = run_ibm.build_circuits(run_ibm.load_plan(), backend)
    one = run_ibm.estimate_quantum_seconds(circuits, backend, shots=4096, n_settings=1)
    two = run_ibm.estimate_quantum_seconds(circuits, backend, shots=4096, n_settings=2)
    assert two > one > 4096 * len(circuits) * 250e-6  # at least the repetition delay of every shot
    assert two <= run_ibm.QUOTA_SECONDS
    assert set(run_ibm.MITIGATION_SETTINGS) == {"none", "dd_twirling"}


def test_hardware_mode_without_credentials_stops_before_any_request(run_ibm, monkeypatch) -> None:
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    monkeypatch.delenv("IBM_QUANTUM_INSTANCE", raising=False)
    with pytest.raises(SystemExit, match="IBM_QUANTUM_TOKEN"):
        run_ibm.get_service()


def test_simulate_end_to_end_without_credentials(run_ibm, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    monkeypatch.delenv("IBM_QUANTUM_INSTANCE", raising=False)
    output = tmp_path / "simulated.json"
    status = run_ibm.main(["--simulate", "--shots", "256", "--max-books", "2", "--output", str(output)])
    assert status == 0
    text = output.read_text(encoding="utf-8")
    report = json.loads(text)
    assert report["mode"] == "simulate" and report["backend"] == "fake_kingston"
    # qiskit-ibm-runtime 0.52.1 prepares the sampler program on the client, dynamical
    # decoupling and twirling included, and local mode runs that same program on Aer.
    assert report["mitigation_applied"] is True and "0.52.1" in report["mitigation_note"]
    assert report["shots"] == 256 and report["p"] == 1
    assert {run["setting"] for run in report["runs"]} == {"none", "dd_twirling"}
    for run in report["runs"]:
        assert run["job_id"]
        for book in run["books"]:
            assert sum(book["counts"].values()) == 256
            assert 0.0 <= book["p_optimum"] <= 1.0 and book["circuit"]["two_qubit_gates"] > 0
    assert report["verdict"] in {"success", "partial success", "failure"}
    for forbidden in ("crn:", "token", "/users/", "account", "instance"):
        assert forbidden not in text.lower(), forbidden


def test_job_record_is_written_after_each_submission_and_never_overwritten(run_ibm, tmp_path) -> None:
    jobs = tmp_path / "jobs.json"
    common = {
        "mode": "hardware",
        "backend": "ibm_kingston",
        "shots": 4096,
        "book_indices": [1, 0],
        "circuits": [{"index": 1, "depth": 300, "two_qubit_gates": 194, "initial_layout": [3, 4]}],
        "backend_candidates": {"ibm_kingston": {"median_cz_error": 0.002}},
    }
    run_ibm.save_job_record(jobs, jobs={"none": "abc123"}, **common)
    run_ibm.save_job_record(jobs, jobs={"none": "abc123", "dd_twirling": "def456"}, **common)
    record = json.loads(jobs.read_text(encoding="utf-8"))
    assert record["jobs"] == {"none": "abc123", "dd_twirling": "def456"}
    assert record["circuits"][0]["two_qubit_gates"] == 194 and "ibm_kingston" in record["backend_candidates"]
    with pytest.raises(SystemExit, match="already exists"):
        run_ibm.ensure_no_previous_jobs(jobs, overwrite=False)
    run_ibm.ensure_no_previous_jobs(jobs, overwrite=True)  # explicit flag allows a new submission


def test_submission_is_refused_when_the_estimate_exceeds_the_quota(run_ibm) -> None:
    with pytest.raises(SystemExit, match="quota"):
        run_ibm.check_quota(run_ibm.QUOTA_SECONDS + 1, force=False)
    run_ibm.check_quota(run_ibm.QUOTA_SECONDS + 1, force=True)
    run_ibm.check_quota(run_ibm.QUOTA_SECONDS - 1, force=False)
