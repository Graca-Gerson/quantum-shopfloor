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
shots, the job IDs and the counts. A failure of the IBM Quantum service (rejected credentials, an
instance the key cannot use, an unavailable device, no network) ends in one line that says what
to check, never in a traceback, and never repeats the token or the instance.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow "python scripts/run_ibm.py" from the repository root
    sys.path.insert(0, str(ROOT))

from src import order_book, qaoa, qubo  # noqa: E402

if TYPE_CHECKING:  # annotation only: importing the service class at run time is not needed
    from qiskit_ibm_runtime import QiskitRuntimeService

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
FINAL_JOB_STATES = ("DONE", "CANCELLED", "ERROR")  # RuntimeJobV2.JOB_FINAL_STATES in 0.52.1

# One line per kind of service failure. They are fixed texts on purpose: several messages of the
# library repeat the instance name or CRN, so the library's own text is never printed.
FAILURE_MESSAGES = {
    "credentials": (
        "IBM Quantum did not accept IBM_QUANTUM_TOKEN: set it to a valid API key of your IBM Quantum account"
    ),
    "instance": (
        "IBM_QUANTUM_INSTANCE is not an instance this API key can use: "
        "set it to the name or CRN of one of your IBM Quantum instances"
    ),
    "network": "could not reach IBM Quantum (network error): check the connection and run again",
    "permission": (
        "IBM Quantum refused the request (not authorized): check the instance's access to the device, its plan and "
        "its quota on the IBM Quantum platform"
    ),
}
NOTHING_SUBMITTED = "nothing was submitted"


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


def _causes(error: BaseException) -> list[BaseException]:
    """List the error and every exception it was raised from or during, outermost first."""
    chain: list[BaseException] = []
    while error is not None and error not in chain:
        chain.append(error)
        error = error.__cause__ or error.__context__
    return chain


def service_failure(error: BaseException, *, connecting: bool = False) -> str | None:
    """Classify a failure raised by the IBM Quantum client.

    Parameters
    ----------
    error : BaseException
        The exception raised by the runtime client or by the HTTP layer under it.
    connecting : bool, optional
        True while the service is being created, where an invalid input can only be the instance.

    Returns
    -------
    str or None
        ``"network"``, ``"credentials"``, ``"instance"``, ``"permission"`` (a refusal after the
        key was accepted), ``"service"`` (any other error of the client), or None for an error
        that does not come from the client (a bug in this script, which must keep its traceback).

    Notes
    -----
    The network is checked first along the whole chain of causes: in qiskit-ibm-runtime 0.52.1
    the account lookup wraps a connection failure in ``InvalidAccountError`` ("... valid API
    token"), which would otherwise be reported as a bad key.
    """
    import requests
    from ibm_cloud_sdk_core import ApiException
    from qiskit_ibm_runtime.accounts.exceptions import AccountsError, CloudResourceNameResolutionError
    from qiskit_ibm_runtime.api.exceptions import RequestsApiError
    from qiskit_ibm_runtime.exceptions import IBMError, IBMInputValueError, IBMNotAuthorizedError

    chain = _causes(error)
    lost = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)
    if any(isinstance(e, lost) or (isinstance(e, RequestsApiError) and e.status_code == -1) for e in chain):
        return "network"
    if isinstance(error, CloudResourceNameResolutionError) or (connecting and isinstance(error, IBMInputValueError)):
        return "instance"
    if isinstance(error, AccountsError):
        return "credentials"
    # IBM Cloud IAM answers 400 "Provided API key could not be found." for an unknown key. Once
    # the service has accepted the key, a 401 or 403 is about access to a device, plan or quota.
    refused = (
        isinstance(error, IBMNotAuthorizedError)
        or (isinstance(error, ApiException) and error.status_code in (400, 401, 403))
        or (isinstance(error, RequestsApiError) and error.status_code in (401, 403))
    )
    if refused:
        return "credentials" if connecting else "permission"
    if isinstance(error, IBMError | ApiException | requests.exceptions.RequestException):
        return "service"
    return None


def failure_line(kind: str, error: BaseException, state: str) -> str:
    """One console line for a service failure: what went wrong, then where the run stands.

    Parameters
    ----------
    kind : str
        Output of :func:`service_failure`.
    error : BaseException
        The exception; only its class name is used, for an error of kind ``"service"``.
    state : str
        What was or was not submitted, and what to do next.

    Returns
    -------
    str
        A single line without the library's message, the token or the instance.
    """
    what = FAILURE_MESSAGES.get(kind, f"IBM Quantum returned an error ({type(error).__name__})")
    return f"{what}; {state}"


def _stop_on_service_failure(error: Exception, state: str, *, connecting: bool = False) -> None:
    """Turn a client failure into a one-line stop; re-raise anything else unchanged."""
    kind = service_failure(error, connecting=connecting)
    if kind is None:
        raise error
    raise SystemExit(failure_line(kind, error, state)) from None


def _runtime_module(runtime: ModuleType | None) -> ModuleType:
    """Return ``qiskit_ibm_runtime``, or the stand-in a test passes (same class names)."""
    if runtime is not None:
        return runtime
    import qiskit_ibm_runtime

    return qiskit_ibm_runtime


def _record_untouched() -> str:
    return f"the saved job IDs in {JOBS_PATH.name} are untouched: run --retrieve again"


def get_service(runtime: ModuleType | None = None, state: str = NOTHING_SUBMITTED) -> QiskitRuntimeService:
    """Connect to IBM Quantum with credentials from the environment only.

    Parameters
    ----------
    runtime : module, optional
        Provider of ``QiskitRuntimeService`` (default: ``qiskit_ibm_runtime``). Tests pass an
        offline stand-in; in production nothing is passed.
    state : str, optional
        Where the run stands, appended to a one-line stop if the service cannot be created
        (default: nothing was submitted; ``--retrieve`` says the saved IDs are untouched).

    Returns
    -------
    qiskit_ibm_runtime.QiskitRuntimeService
        The authenticated service.

    Raises
    ------
    SystemExit
        If IBM_QUANTUM_TOKEN or IBM_QUANTUM_INSTANCE is missing (checked before the service is
        created, so no request is made), or if the service rejects them or cannot be reached
        (one line, see :func:`service_failure`).
    """
    missing = [name for name in ("IBM_QUANTUM_TOKEN", "IBM_QUANTUM_INSTANCE") if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"set {' and '.join(missing)} in the environment (see .env.example)")
    try:
        return _runtime_module(runtime).QiskitRuntimeService(
            channel=CHANNEL, token=os.environ["IBM_QUANTUM_TOKEN"], instance=os.environ["IBM_QUANTUM_INSTANCE"]
        )
    except Exception as error:  # noqa: BLE001 - classified below; anything else is re-raised
        _stop_on_service_failure(error, state, connecting=True)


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

    Raises
    ------
    SystemExit
        In one line, before anything is submitted, if a device cannot be used (retired, paused
        or outside the instance) or the service fails. The run stops rather than dropping the
        device, because the pre-registered rule compares all three; ``--backend`` is the
        deliberate way to choose among the devices that remain.
    """
    from qiskit.providers.exceptions import QiskitBackendNotFoundError

    names = [requested] if requested else list(HARDWARE_BACKENDS)
    backends, summaries = {}, {}
    for name in names:
        try:
            backends[name] = service.backend(name)
            summaries[name] = qaoa.calibration_summary(backends[name])
        except QiskitBackendNotFoundError:
            others = " or ".join(n for n in HARDWARE_BACKENDS if n != name)
            raise SystemExit(
                f"device {name} is not available to this account now (retired, paused or outside the instance): "
                f"check it on the IBM Quantum platform, or choose another with --backend ({others}); "
                f"{NOTHING_SUBMITTED}"
            ) from None
        except Exception as error:  # noqa: BLE001 - classified below; anything else is re-raised
            _stop_on_service_failure(error, NOTHING_SUBMITTED)
    return backends[qaoa.choose_fake_backend(summaries)], summaries


def _sampler(backend, setting: str, shots: int, simulate: bool, runtime: ModuleType | None = None):
    sampler = _runtime_module(runtime).SamplerV2(mode=backend)  # job mode: the Open Plan does not allow sessions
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


def circuit_info(circuits: list[dict]) -> list[dict]:
    """Cost of each submitted circuit, recorded at submission time.

    Parameters
    ----------
    circuits : list of dict
        Output of :func:`build_circuits`.

    Returns
    -------
    list of dict
        ``index``, ``depth``, ``two_qubit_gates`` and ``initial_layout`` of each transpiled
        circuit, so a later retrieval reports exactly what ran (a new transpilation on a newer
        calibration could choose other qubits).
    """
    return [
        {
            "index": c["index"],
            "depth": int(c["circuit"].depth()),
            "two_qubit_gates": int(sum(1 for inst in c["circuit"].data if inst.operation.num_qubits == 2)),
            "initial_layout": [int(q) for q in c["circuit"].layout.initial_index_layout(filter_ancillas=True)],
        }
        for c in circuits
    ]


def save_job_record(
    path: Path,
    mode: str,
    backend: str,
    shots: int,
    jobs: dict[str, str],
    book_indices: list[int],
    circuits: list[dict] | None = None,
    backend_candidates: dict | None = None,
    estimate: float | None = None,
) -> None:
    """Write the job IDs, called again after each submission so no ID is ever lost.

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
        Job ID of each mitigation setting submitted so far.
    book_indices : list of int
        Books in circuit order.
    circuits : list of dict, optional
        Output of :func:`circuit_info` (cost of what was submitted).
    backend_candidates : dict, optional
        Calibration summaries used to choose the backend, at submission time.
    estimate : float, optional
        Estimated quantum seconds printed before submission.
    """
    record = {
        "mode": mode,
        "backend": backend,
        "shots": shots,
        "submitted_utc": _now(),
        "jobs": jobs,
        "book_indices": book_indices,
        "p": 1,
        "circuits": circuits or [],
        "backend_candidates": backend_candidates or {},
        "estimated_quantum_seconds": None if estimate is None else round(estimate, 1),
    }
    Path(path).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def ensure_no_previous_jobs(path: Path, overwrite: bool) -> None:
    """Refuse to start a new submission over the record of an earlier one.

    Parameters
    ----------
    path : pathlib.Path
        The job record.
    overwrite : bool
        Explicit permission to replace it (``--overwrite-jobs``).

    Raises
    ------
    SystemExit
        If the record exists and ``overwrite`` is False: its job IDs would be lost.
    """
    if Path(path).exists() and not overwrite:
        raise SystemExit(f"{Path(path).name} already exists: retrieve those jobs (--retrieve) or pass --overwrite-jobs")


def check_quota(estimate: float, force: bool) -> None:
    """Stop before submission if the estimate exceeds the Open Plan quota.

    Parameters
    ----------
    estimate : float
        Estimated quantum seconds.
    force : bool
        Submit anyway (``--force-over-quota``).

    Raises
    ------
    SystemExit
        If ``estimate`` is above ``QUOTA_SECONDS`` and ``force`` is False.
    """
    if estimate > QUOTA_SECONDS and not force:
        raise SystemExit(f"estimate {estimate:.0f} s exceeds the {QUOTA_SECONDS:.0f} s quota; nothing submitted")


def _report(
    mode: str,
    backend_name: str,
    shots: int,
    problems: list[tuple[int, qaoa.Problem]],
    info: list[dict],
    results: dict,
    summaries: dict,
    estimate: float,
    submitted_utc: str | None = None,
) -> dict:
    """Assemble the saved report: counts, pre-registered metrics and the noisy-table verdict.

    ``date_utc`` is when the report was written; ``submitted_utc`` is when the jobs were sent
    (from the job record), which is the date to quote as evidence of a hardware run.
    """
    ideal = json.loads(IDEAL_PATH.read_text(encoding="utf-8"))
    runs = []
    for setting, (job_id, pub_results) in results.items():
        books = []
        for (index, problem), cost, pub in zip(problems, info, pub_results, strict=True):
            counts = pub.data.meas.get_counts()
            # Measured shots: the best sample is the best feasible allocation actually observed.
            m = qaoa.metrics(problem, qaoa.counts_to_probabilities(counts, problem.n_qubits), resample=False)
            ideal_p = ideal["books"][index]["by_p"]["1"]["p_optimum"]
            books.append(
                {
                    "index": index,
                    "counts": dict(sorted(counts.items())),
                    **m,
                    "ideal_p_optimum": ideal_p,
                    "fraction_of_ideal": m["p_optimum"] / ideal_p if ideal_p > 0 else 0.0,
                    "circuit": {k: cost[k] for k in ("depth", "two_qubit_gates", "initial_layout")},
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
        "submitted_utc": submitted_utc,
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


def console_summary(report: dict) -> list[str]:
    """Lines printed at the end of a submission and of ``--retrieve``: the evidence on screen.

    The screen recording of the hardware run shows these lines, so they carry what the video
    needs (backend, shots, job IDs, the measured median probability of sampling the optimum next
    to the uniform reference, and the verdict) and nothing that identifies the account.

    Parameters
    ----------
    report : dict
        Report as written by the script (``hardware_run.json`` or the rehearsal file).

    Returns
    -------
    list of str
        One line for the backend, one per mitigation setting, and the verdict line last.
        Probabilities are in percent with two decimals.
    """
    head = f"backend {report['backend']}, {report['shots']} shots"
    if report.get("submitted_utc"):
        head += f", submitted {report['submitted_utc']}"
    lines = [head]
    for run in report["runs"]:
        lines.append(
            f"  {run['setting']}: job {run['job_id']}, median P(optimum) {100 * run['median_p_optimum']:.2f} % "
            f"(uniform {100 * qaoa.UNIFORM_P_OPTIMUM:.2f} %)"
        )
    lines.append(f"verdict (noisy-layer table, without mitigation): {report['verdict']}")
    return lines


# --- Entry point -----------------------------------------------------------------------------


def main(argv: list[str] | None = None, *, runtime: ModuleType | None = None) -> int:
    """Command-line entry point.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (default: ``sys.argv[1:]``).
    runtime : module, optional
        Provider of ``QiskitRuntimeService`` and ``SamplerV2`` (default: ``qiskit_ibm_runtime``).
        Only the tests pass it, with an offline stand-in; the command line never does.

    Returns
    -------
    int
        Exit status: 0 on success, 1 if the user declines the submission.

    Raises
    ------
    SystemExit
        With a one-line message (no traceback) when credentials are missing, the quota or the
        job record forbids the submission, or a job fails or is not ready.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulate", action="store_true", help="rehearse on the fake Kingston backend, locally")
    parser.add_argument("--retrieve", action="store_true", help="fetch submitted hardware jobs by their saved IDs")
    parser.add_argument("--backend", help="force a hardware backend instead of the calibration rule")
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--max-books", type=int, default=None, help="use only the first books (rehearsal)")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite-jobs", action="store_true", help="replace an earlier job record")
    parser.add_argument("--force-over-quota", action="store_true", help="submit even if the estimate exceeds the quota")
    args = parser.parse_args(argv)
    saved: dict[str, str] = {}  # job IDs written to JOBS_PATH by this run, filled as they are saved
    try:
        return _run(args, runtime, saved)
    except KeyboardInterrupt:
        # Ctrl-C anywhere (prompt, transpilation, between submissions): one line, no traceback,
        # because a traceback prints local paths on a screen recording.
        if saved:
            raise SystemExit(
                f"interrupted; job IDs saved in {JOBS_PATH.name} ({', '.join(saved)}): "
                "check them with --retrieve and the workloads page before sending again"
            ) from None
        raise SystemExit("interrupted: not submitted") from None


def _run(args: argparse.Namespace, runtime: ModuleType | None, saved: dict[str, str]) -> int:
    """Body of :func:`main` after the arguments are parsed; records each saved job ID in ``saved``."""
    plan = load_plan()
    if args.simulate:
        backend = qaoa.load_fake_backend(SIMULATED_BACKEND)
        summaries = {SIMULATED_BACKEND: qaoa.calibration_summary(backend)}
        mode, output = "simulate", args.output or SIMULATED_PATH
    else:
        service = get_service(runtime, _record_untouched() if args.retrieve else NOTHING_SUBMITTED)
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
    info = circuit_info(circuits)
    if mode == "hardware":
        check_quota(estimate, args.force_over_quota)
        ensure_no_previous_jobs(JOBS_PATH, args.overwrite_jobs)
        if not args.yes and input("submit? type yes to continue: ").strip().lower() != "yes":
            print("not submitted")
            return 1

    jobs, job_ids = {}, {}
    for setting in MITIGATION_SETTINGS:
        sampler = _sampler(backend, setting, args.shots, mode == "simulate", runtime)
        try:
            jobs[setting] = sampler.run([c["circuit"] for c in circuits])
        except Exception as error:  # noqa: BLE001 - classified below; anything else is re-raised
            # The request may have reached the service before the connection failed, so the
            # workloads page is the place to check before anything is sent again.
            ids = ", ".join(f"{s} = {i}" for s, i in saved.items())
            _stop_on_service_failure(
                error,
                f"job IDs saved in {JOBS_PATH.name} ({ids}): check them with --retrieve and the workloads page "
                "before sending again"
                if saved
                else "check the IBM Quantum workloads page before sending again: the request may have reached it",
            )
        job_ids[setting] = jobs[setting].job_id()
        if mode == "hardware":  # saved after every submission: a later failure cannot lose this ID
            save_job_record(
                JOBS_PATH,
                mode,
                backend.name,
                args.shots,
                job_ids,
                [c["index"] for c in circuits],
                info,
                summaries,
                estimate,
            )
            saved[setting] = job_ids[setting]
            print(f"job ID saved to {JOBS_PATH.name}: {setting} = {job_ids[setting]}")
    # result() waits for the job; on hardware the IDs are already saved, so a failure here is
    # reported in one line and the jobs can still be inspected later with --retrieve.
    hint = (
        f"; the job IDs are saved in {JOBS_PATH.name}: check them later with --retrieve" if mode == "hardware" else ""
    )
    results = {setting: (job_ids[setting], _wait_for_result(setting, job, hint)) for setting, job in jobs.items()}
    problems = [(c["index"], c["problem"]) for c in circuits]
    submitted = json.loads(JOBS_PATH.read_text(encoding="utf-8"))["submitted_utc"] if mode == "hardware" else None
    report = _report(mode, backend.name, args.shots, problems, info, results, summaries, estimate, submitted)
    Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(console_summary(report)))
    return 0


# An instance identifier ("crn:v1:...") must never reach the console, even inside a message
# written by the service; it is replaced before printing.
_INSTANCE_ID = re.compile(r"crn:[^\s,;'\"]*", re.IGNORECASE)


def _ended_message(setting: str, job) -> str:
    reason = _INSTANCE_ID.sub("[instance]", job.error_message() or "")
    return f"job {job.job_id()} ({setting}) ended with status {job.status()}" + (f": {reason}" if reason else "")


def _wait_for_result(setting: str, job, hint: str = "") -> list:
    """Wait for a submitted job and return its pub results, or stop with a one-line message.

    Parameters
    ----------
    setting : str
        Mitigation setting of the job (for the message).
    job : qiskit_ibm_runtime.RuntimeJobV2
        A job just submitted.
    hint : str, optional
        Appended to the message (where the job IDs are saved).

    Returns
    -------
    list
        One ``SamplerPubResult`` per circuit.

    Raises
    ------
    SystemExit
        If the job failed, was cancelled or ran out of time, or the wait was interrupted with
        Ctrl-C (one line, no traceback).
    """
    from qiskit_ibm_runtime.exceptions import (
        RuntimeInvalidStateError,
        RuntimeJobFailureError,
        RuntimeJobMaxTimeoutError,
    )

    try:
        return list(job.result())
    except (RuntimeJobFailureError, RuntimeInvalidStateError, RuntimeJobMaxTimeoutError):
        raise SystemExit(_ended_message(setting, job) + hint) from None
    except KeyboardInterrupt:
        # Ctrl-C during a long queue: a traceback would print local paths on screen. The IDs are
        # already saved on hardware, so the wait can be resumed with --retrieve.
        raise SystemExit(f"stopped waiting for job {job.job_id()} ({setting})" + hint) from None
    except Exception as error:  # noqa: BLE001 - classified below; anything else is re-raised
        _stop_on_service_failure(error, f"job {job.job_id()} ({setting}) was sent" + hint)


def _fetch_finished(service, setting: str, job_id: str) -> list:
    """Fetch a saved job without waiting: only a DONE job has results to collect.

    Parameters
    ----------
    service : qiskit_ibm_runtime.QiskitRuntimeService
        Authenticated service.
    setting : str
        Mitigation setting of the job (for the message).
    job_id : str
        Saved job ID.

    Returns
    -------
    list
        One ``SamplerPubResult`` per circuit.

    Raises
    ------
    SystemExit
        If the ID is unknown, the job failed or was cancelled, or it is still queued or running.
        The status is read before ``result()``, which in qiskit-ibm-runtime 0.52.1 waits with no
        time limit: a queued job would otherwise keep --retrieve waiting indefinitely.
    """
    from qiskit_ibm_runtime.exceptions import RuntimeJobNotFound

    untouched = _record_untouched()
    try:
        job = service.job(job_id)
        status = job.status()
        if status in FINAL_JOB_STATES and status != "DONE":
            raise SystemExit(_ended_message(setting, job))
        if status != "DONE":
            raise SystemExit(f"job {job_id} ({setting}) is still {status}: run --retrieve again later")
        return list(job.result())
    except RuntimeJobNotFound:
        raise SystemExit(f"job {job_id} ({setting}) was not found by the service: check {JOBS_PATH.name}") from None
    except Exception as error:  # noqa: BLE001 - classified below; anything else is re-raised
        _stop_on_service_failure(error, untouched)


def _retrieve(service, output: Path) -> int:
    """Rebuild the hardware report from the saved job IDs, without transpiling again.

    The circuit cost and the calibration summaries come from the record written at submission,
    so the report describes exactly what ran. Every job is checked before the report is
    written, so a partial report is never saved.
    """
    if not JOBS_PATH.exists():
        raise SystemExit(f"no job record ({JOBS_PATH.name}): submit first with python scripts/run_ibm.py")
    record = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    plan = load_plan()
    if plan["book_indices"][: len(record["book_indices"])] != record["book_indices"]:
        raise SystemExit("saved book order does not match the plan")
    books = order_book.sample_books(order_book.build_context(), n_books=qaoa.N_IDEAL_BOOKS)
    problems = [(i, qaoa.prepare(qubo.from_book(books[i]))) for i in record["book_indices"]]
    # The record is saved with sorted keys; follow MITIGATION_SETTINGS so the rebuilt report lists
    # the runs in the same order as the report written at submission.
    saved = [(setting, record["jobs"][setting]) for setting in MITIGATION_SETTINGS if setting in record["jobs"]]
    results = {setting: (job_id, _fetch_finished(service, setting, job_id)) for setting, job_id in saved}
    report = _report(
        "hardware",
        record["backend"],
        record["shots"],
        problems,
        record["circuits"],
        results,
        record["backend_candidates"],
        record["estimated_quantum_seconds"] or 0.0,
        record["submitted_utc"],
    )
    Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(console_summary(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
