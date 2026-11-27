"""Run the primary QAOA (p = 1) on IBM hardware, or rehearse the same steps on a fake backend.

What goes to hardware is fixed by the pre-registered plan: the primary QAOA (expected-energy
objective) at the chosen depth p = 1, with the angles found on the ideal simulator, on the six
noisy-layer books (the showcase plus five others), 4,096 shots each. The secondary CVaR
analysis does not go to hardware. Every circuit is sent twice: without error suppression and
with dynamical decoupling plus Pauli twirling, so the result can be reported with and without
them. In qiskit-ibm-runtime 0.52.1 the sampler builds that program on the client, so the
--simulate rehearsal runs the same decoupling and twirling on the noisy simulator.

Usage, from the repository root::

    python scripts/run_ibm.py --simulate              # fake Kingston on this computer; no account needed
    python scripts/run_ibm.py                         # real hardware: estimate, confirm, submit
    python scripts/run_ibm.py --retrieve              # fetch the submitted jobs by their IDs

Credentials are read only from the environment variables IBM_QUANTUM_TOKEN and
IBM_QUANTUM_INSTANCE (see .env.example). Nothing that identifies the account (token, instance
CRN, organization) is printed or written; the saved files keep the backend name, the date, the
shots, the job IDs and the counts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow "python scripts/run_ibm.py" from the repository root
    sys.path.insert(0, str(ROOT))

from src import order_book, qaoa, qubo  # noqa: E402

IDEAL_PATH = ROOT / "results" / "qaoa_ideal.json"
HARDWARE_PATH = ROOT / "results" / "hardware_run.json"
SIMULATED_PATH = ROOT / "results" / "hardware_rehearsal.json"
JOBS_PATH = ROOT / "results" / "hardware_jobs.json"

HARDWARE_BACKENDS = ("ibm_kingston", "ibm_fez", "ibm_marrakesh")
SIMULATED_BACKEND = "FakeKingston"
CHANNEL = "ibm_quantum_platform"
SHOTS = qaoa.SHOTS
QUOTA_SECONDS = 600.0  # Open Plan: 10 minutes of quantum time every 28 days
PUB_OVERHEAD_SECONDS = 2.0  # loading and compiling one circuit on the device, per circuit
JOB_OVERHEAD_SECONDS = 10.0  # job setup, per job
SAFETY_FACTOR = 2.0  # the estimate is our own model, not IBM's meter, so it is doubled
MITIGATION_SETTINGS = {
    "none": {"dynamical_decoupling": False, "twirling": False},
    "dd_twirling": {"dynamical_decoupling": True, "twirling": True},
}


# --- What to run -----------------------------------------------------------------------------


def load_plan(path: Path = IDEAL_PATH) -> dict:
    """Read the primary ideal-layer results and extract what goes to hardware.

    Parameters
    ----------
    path : pathlib.Path, optional
        Ideal-layer results (default ``results/qaoa_ideal.json``).

    Returns
    -------
    dict
        ``p``, ``objective``, ``book_indices`` (showcase first) and ``params`` per book index.

    Raises
    ------
    ValueError
        If the file is not the primary, pre-registered analysis, or its chosen depth is not 1.
    """
    ideal = json.loads(Path(path).read_text(encoding="utf-8"))
    if ideal.get("analysis") != "primary (pre-registered)" or ideal.get("objective") != "expected energy":
        raise ValueError("only the primary (pre-registered) QAOA goes to hardware; the CVaR analysis does not")
    if ideal["chosen_p"] != 1:
        raise ValueError(f"the plan sends p = 1 to hardware, but the ideal results chose p = {ideal['chosen_p']}")
    showcase = order_book.load_results()["showcase"]["index"]
    indices = qaoa.noisy_book_indices(showcase)
    params = {i: [float(x) for x in ideal["books"][i]["by_p"]["1"]["params"]] for i in indices}
    return {"p": 1, "objective": ideal["objective"], "book_indices": indices, "params": params}


def build_circuits(plan: dict, backend, max_books: int | None = None) -> list[dict]:
    """Bind and transpile one circuit per book for the target backend.

    Parameters
    ----------
    plan : dict
        Output of :func:`load_plan`.
    backend : qiskit.providers.BackendV2
        Target backend (real or fake).
    max_books : int, optional
        Use only the first books (for quick rehearsals and tests).

    Returns
    -------
    list of dict
        ``index``, ``problem`` (:class:`src.qaoa.Problem`) and ``circuit`` (transpiled).

    Notes
    -----
    ``optimization_level = 3`` scores candidate layouts with the backend's own calibrated
    error rates (VF2 post-layout), so the circuit lands on the lowest-error qubits available.
    """
    books = order_book.sample_books(order_book.build_context(), n_books=qaoa.N_IDEAL_BOOKS)
    out = []
    for index in plan["book_indices"][:max_books]:
        problem = qaoa.prepare(qubo.from_book(books[index]))
        bound = qaoa.bind_parameters(qaoa.build_circuit(problem, plan["p"]), np.array(plan["params"][index]))
        out.append({"index": index, "problem": problem, "circuit": qaoa.transpile_for(bound, backend)})
    return out


def estimate_quantum_seconds(circuits: list[dict], backend, shots: int, n_settings: int) -> float:
    """Conservative estimate of the quantum time a submission will use, in seconds.

    Parameters
    ----------
    circuits : list of dict
        Output of :func:`build_circuits`.
    backend : qiskit.providers.BackendV2
        Target backend (gives gate durations and the repetition delay).
    shots : int
        Shots per circuit.
    n_settings : int
        Number of mitigation settings (one job each).

    Returns
    -------
    float
        Estimated quantum seconds: every shot costs the circuit duration plus the repetition
        delay, every circuit and job adds a fixed overhead, and the total is doubled.

    Notes
    -----
    This is our own model, not IBM's meter. It is printed before submission and the run asks
    for confirmation, so a wrong estimate cannot silently spend the quota.
    """
    rep_delay = float(getattr(backend, "default_rep_delay", None) or 250e-6)
    per_setting = sum(shots * (c["circuit"].estimate_duration(backend.target, unit="s") + rep_delay) for c in circuits)
    per_setting += PUB_OVERHEAD_SECONDS * len(circuits)
    return SAFETY_FACTOR * n_settings * (per_setting + JOB_OVERHEAD_SECONDS)


# --- Where to run ----------------------------------------------------------------------------


def get_service():
    """Connect to IBM Quantum with credentials from the environment only.

    Returns
    -------
    qiskit_ibm_runtime.QiskitRuntimeService
        The authenticated service.

    Raises
    ------
    SystemExit
        If IBM_QUANTUM_TOKEN or IBM_QUANTUM_INSTANCE is missing (no request is made).
    """
    missing = [name for name in ("IBM_QUANTUM_TOKEN", "IBM_QUANTUM_INSTANCE") if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"set {' and '.join(missing)} in the environment (see .env.example)")
    from qiskit_ibm_runtime import QiskitRuntimeService

    return QiskitRuntimeService(
        channel=CHANNEL, token=os.environ["IBM_QUANTUM_TOKEN"], instance=os.environ["IBM_QUANTUM_INSTANCE"]
    )


def choose_hardware_backend(service, requested: str | None = None):
    """Pick the device by the same rule as the fake backend, on today's calibration.

    Parameters
    ----------
    service : qiskit_ibm_runtime.QiskitRuntimeService
        Authenticated service.
    requested : str, optional
        Force a backend name instead of applying the rule.

    Returns
    -------
    tuple
        ``(backend, summaries)``: the chosen backend and the calibration summary of each
        candidate (backend names and error medians only).
    """
    names = [requested] if requested else list(HARDWARE_BACKENDS)
    backends = {name: service.backend(name) for name in names}
    summaries = {name: qaoa.calibration_summary(b) for name, b in backends.items()}
    return backends[qaoa.choose_fake_backend(summaries)], summaries


def _sampler(backend, setting: str, shots: int, simulate: bool):
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)  # job mode: the Open Plan does not allow sessions
    sampler.options.default_shots = shots
    if MITIGATION_SETTINGS[setting]["dynamical_decoupling"]:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
    if MITIGATION_SETTINGS[setting]["twirling"]:
        sampler.options.twirling.enable_gates = True
        sampler.options.twirling.enable_measure = True
    if simulate:
        sampler.options.simulator.seed_simulator = qaoa.SEED
    return sampler


# --- Records ---------------------------------------------------------------------------------


def _runtime_version() -> str:
    import qiskit_ibm_runtime

    return qiskit_ibm_runtime.__version__


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_job_record(
    path: Path, mode: str, backend: str, shots: int, jobs: dict[str, str], book_indices: list[int]
) -> None:
    """Write the job IDs right after submission, so results can be fetched later by ID.

    Parameters
    ----------
    path : pathlib.Path
        Where to write the record.
    mode : str
        ``"hardware"`` or ``"simulate"``.
    backend : str
        Backend name.
    shots : int
        Shots per circuit.
    jobs : dict of str to str
        Job ID for each mitigation setting.
    book_indices : list of int
        Books in circuit order.
    """
    record = {
        "mode": mode,
        "backend": backend,
        "shots": shots,
        "submitted_utc": _now(),
        "jobs": jobs,
        "book_indices": book_indices,
        "p": 1,
    }
    Path(path).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _report(
    mode: str, backend_name: str, shots: int, circuits: list[dict], results: dict, summaries: dict, estimate: float
) -> dict:
    """Assemble the saved report: counts, pre-registered metrics and the noisy-table verdict."""
    ideal = json.loads(IDEAL_PATH.read_text(encoding="utf-8"))
    runs = []
    for setting, (job_id, pub_results) in results.items():
        books = []
        for item, pub in zip(circuits, pub_results, strict=True):
            counts = pub.data.meas.get_counts()
            problem = item["problem"]
            m = qaoa.metrics(problem, qaoa.counts_to_probabilities(counts, problem.n_qubits), shots=shots)
            ideal_p = ideal["books"][item["index"]]["by_p"]["1"]["p_optimum"]
            books.append(
                {
                    "index": item["index"],
                    "counts": dict(sorted(counts.items())),
                    **m,
                    "ideal_p_optimum": ideal_p,
                    "fraction_of_ideal": m["p_optimum"] / ideal_p if ideal_p > 0 else 0.0,
                    "circuit": {
                        "depth": int(item["circuit"].depth()),
                        "two_qubit_gates": int(
                            sum(1 for inst in item["circuit"].data if inst.operation.num_qubits == 2)
                        ),
                        "initial_layout": [
                            int(q) for q in item["circuit"].layout.initial_index_layout(filter_ancillas=True)
                        ],
                    },
                }
            )
        runs.append(
            {
                "setting": setting,
                "job_id": job_id,
                "median_p_optimum": float(np.median([b["p_optimum"] for b in books])),
                "verdict": qaoa.verdict_noisy([b["p_optimum"] for b in books], [b["fraction_of_ideal"] for b in books]),
                "books": books,
            }
        )
    primary = next(r for r in runs if r["setting"] == "none")
    return {
        "mode": mode,
        "backend": backend_name,
        "date_utc": _now(),
        "shots": shots,
        "p": 1,
        "objective": "expected energy",
        "estimated_quantum_seconds": round(estimate, 1),
        "mitigation_settings": MITIGATION_SETTINGS,
        "mitigation_applied": True,
        "mitigation_note": (
            f"qiskit-ibm-runtime {_runtime_version()} prepares the sampler program on the client, "
            "with dynamical decoupling (XY4) and Pauli twirling of gates and measurements when enabled; "
            "in simulate mode that same program runs on Aer with the fake backend's noise model"
        ),
        "backend_candidates": summaries,
        "verdict": primary["verdict"],
        "verdict_rule": "noisy-layer table of docs/experiment_plan.md, judged on the run without mitigation",
        "runs": runs,
    }


# --- Entry point -----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (default: ``sys.argv[1:]``).

    Returns
    -------
    int
        Exit status: 0 on success, 1 if the user declines the submission.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulate", action="store_true", help="rehearse on the fake Kingston backend, locally")
    parser.add_argument("--retrieve", action="store_true", help="fetch submitted hardware jobs by their saved IDs")
    parser.add_argument("--backend", help="force a hardware backend instead of the calibration rule")
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--max-books", type=int, default=None, help="use only the first books (rehearsal)")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    plan = load_plan()
    if args.simulate:
        backend = qaoa.load_fake_backend(SIMULATED_BACKEND)
        summaries = {SIMULATED_BACKEND: qaoa.calibration_summary(backend)}
        mode, output = "simulate", args.output or SIMULATED_PATH
    else:
        service = get_service()
        if args.retrieve:
            return _retrieve(service, args.output or HARDWARE_PATH)
        backend, summaries = choose_hardware_backend(service, args.backend)
        mode, output = "hardware", args.output or HARDWARE_PATH

    circuits = build_circuits(plan, backend, args.max_books)
    estimate = estimate_quantum_seconds(circuits, backend, args.shots, len(MITIGATION_SETTINGS))
    print(
        f"{mode} on {backend.name}: {len(circuits)} circuits x {len(MITIGATION_SETTINGS)} settings x {args.shots} shots"
    )
    print(f"estimated quantum time (our conservative model): {estimate:.0f} s of a {QUOTA_SECONDS:.0f} s quota")
    if mode == "hardware" and not args.yes and input("submit? type yes to continue: ").strip().lower() != "yes":
        print("not submitted")
        return 1

    jobs = {}
    for setting in MITIGATION_SETTINGS:
        jobs[setting] = _sampler(backend, setting, args.shots, mode == "simulate").run([c["circuit"] for c in circuits])
    job_ids = {setting: job.job_id() for setting, job in jobs.items()}
    if mode == "hardware":
        save_job_record(JOBS_PATH, mode, backend.name, args.shots, job_ids, [c["index"] for c in circuits])
        print(f"job IDs saved to {JOBS_PATH.relative_to(ROOT)}: {job_ids}")
    results = {setting: (job_ids[setting], list(job.result())) for setting, job in jobs.items()}
    report = _report(mode, backend.name, args.shots, circuits, results, summaries, estimate)
    Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"verdict (noisy-layer table, without mitigation): {report['verdict']}")
    return 0


def _retrieve(service, output: Path) -> int:
    """Rebuild the hardware report from the saved job IDs."""
    record = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    backend = service.backend(record["backend"])
    plan = load_plan()
    circuits = build_circuits(plan, backend)
    if [c["index"] for c in circuits] != record["book_indices"]:
        raise SystemExit("saved book order does not match the plan")
    results = {setting: (job_id, list(service.job(job_id).result())) for setting, job_id in record["jobs"].items()}
    summaries = {record["backend"]: qaoa.calibration_summary(backend)}
    estimate = estimate_quantum_seconds(circuits, backend, record["shots"], len(record["jobs"]))
    report = _report("hardware", record["backend"], record["shots"], circuits, results, summaries, estimate)
    Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"verdict (noisy-layer table, without mitigation): {report['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
