"""Offline test double of the part of qiskit-ibm-runtime 0.52.1 that scripts/run_ibm.py uses.

The double replaces only what would reach IBM: ``QiskitRuntimeService`` (``backend``, ``job``)
and ``SamplerV2`` (``options``, ``run``), with jobs that follow ``RuntimeJobV2`` (``job_id``,
``status``, ``error_message``, ``result``). Everything else is the real library, so the script is
exercised against real behaviour:

- the backends are the fake Heron snapshots (``FakeKingston``, ``FakeFez``, ``FakeMarrakesh``),
  so transpilation, calibration summaries and the duration estimate run on real targets;
- the sampler options are the real ``SamplerOptions``, which validate every assignment, so a
  misspelled or invalid mitigation option fails here as it would on the real sampler;
- the results are real ``PrimitiveResult`` / ``SamplerPubResult`` / ``BitArray`` containers;
- the errors are the real runtime exceptions (``RuntimeJobNotFound``, ``RuntimeJobFailureError``,
  ``RuntimeInvalidStateError``).

One deliberate difference: the real ``RuntimeJobV2.result()`` waits with no timeout until the
job reaches a final state. Here, calling ``result()`` on a job that is not final raises
``AssertionError``, so a test fails instead of hanging when the script would block forever.
"""

from __future__ import annotations

import json
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives.containers import BitArray, DataBin, PrimitiveResult, SamplerPubResult
from qiskit.providers.exceptions import QiskitBackendNotFoundError
from qiskit_ibm_runtime.exceptions import RuntimeInvalidStateError, RuntimeJobFailureError, RuntimeJobNotFound
from qiskit_ibm_runtime.options import SamplerOptions

FINAL_STATES = ("DONE", "CANCELLED", "ERROR")  # RuntimeJobV2.JOB_FINAL_STATES in 0.52.1
DEVICE_TO_FAKE = {"ibm_kingston": "FakeKingston", "ibm_fez": "FakeFez", "ibm_marrakesh": "FakeMarrakesh"}


def counts_for(circuit: QuantumCircuit, shots: int, seed: int) -> dict[str, int]:
    """Reproducible counts over the circuit's measured bits (any bitstring may appear).

    Parameters
    ----------
    circuit : qiskit.QuantumCircuit
        The submitted circuit (gives the number of classical bits).
    shots : int
        Total number of shots.
    seed : int
        Seed of the sampling.

    Returns
    -------
    dict of str to int
        Bitstring (Qiskit order, qubit 0 on the right) to number of shots.
    """
    rng = np.random.default_rng(seed)
    n_bits = circuit.num_clbits
    draws = rng.integers(0, 2**n_bits, size=shots)
    values, freq = np.unique(draws, return_counts=True)
    return {format(int(v), f"0{n_bits}b"): int(f) for v, f in zip(values, freq, strict=True)}


def primitive_result(counts_per_pub: list[dict[str, int]], n_bits: int) -> PrimitiveResult:
    """Wrap counts in the real result containers, register named ``meas`` (``measure_all``).

    Parameters
    ----------
    counts_per_pub : list of dict
        Counts of each circuit, in submission order.
    n_bits : int
        Number of measured bits.

    Returns
    -------
    qiskit.primitives.containers.PrimitiveResult
        One ``SamplerPubResult`` per circuit.
    """
    pubs = [SamplerPubResult(DataBin(meas=BitArray.from_counts(c, num_bits=n_bits))) for c in counts_per_pub]
    return PrimitiveResult(pubs)


@dataclass
class FakeJob:
    """A runtime job with a fixed status; mirrors the ``RuntimeJobV2`` methods the script calls."""

    job_id_value: str
    status_value: str = "DONE"
    result_value: PrimitiveResult | None = None
    error: str | None = None
    result_calls: int = 0
    result_error: BaseException | None = None  # raised by result(), e.g. a network failure

    def job_id(self) -> str:
        """Return the job ID."""
        return self.job_id_value

    def status(self) -> str:
        """Return one of INITIALIZING, QUEUED, RUNNING, CANCELLED, DONE, ERROR."""
        return self.status_value

    def error_message(self) -> str | None:
        """Return the failure reason, or None."""
        return self.error

    def result(self) -> PrimitiveResult:
        """Return the result, raising like ``RuntimeJobV2.result`` does for ERROR and CANCELLED."""
        self.result_calls += 1
        if self.result_error is not None:
            raise self.result_error
        if self.status_value not in FINAL_STATES:
            raise AssertionError(f"result() on a {self.status_value} job would block forever on the real runtime")
        if self.status_value == "ERROR":
            raise RuntimeJobFailureError(f"Unable to retrieve job result. {self.error}")
        if self.status_value == "CANCELLED":
            raise RuntimeInvalidStateError(f"Unable to retrieve result for job {self.job_id_value}. Job was cancelled.")
        return self.result_value


@dataclass
class Submission:
    """What one ``SamplerV2.run`` call received."""

    backend_name: str
    options: SamplerOptions
    circuits: list
    job: FakeJob


@dataclass
class FakeRuntime:
    """Namespace that stands in for the ``qiskit_ibm_runtime`` module inside the script.

    Attributes
    ----------
    jobs : dict
        Jobs the fake service can retrieve, by ID (submissions are added automatically).
    submissions : list of Submission
        Every ``SamplerV2.run`` call, in order.
    service_kwargs : list of dict
        Keyword arguments of every ``QiskitRuntimeService(...)`` construction.
    backend_requests : list of str
        Every ``service.backend(name)`` call.
    submit_status : str
        Status given to newly submitted jobs (``"DONE"`` by default).
    watch_path : pathlib.Path, optional
        A file whose content is captured at the moment of every submission (the job record),
        so a test can check what was already saved before each job was sent.
    record_at_submission : list
        Parsed JSON of ``watch_path`` at each submission, or None when the file did not exist.
    connect_error : BaseException, optional
        Raised by the service constructor (rejected credentials, unknown instance, no network).
    unavailable : set of str
        Device names whose ``service.backend(name)`` raises ``QiskitBackendNotFoundError``.
    run_errors : dict of int to BaseException
        Raised by the ``SamplerV2.run`` call of that number (0 = first submission).
    lookup_error : BaseException, optional
        Raised by ``service.job(job_id)`` (the --retrieve lookup).
    """

    jobs: dict[str, FakeJob] = field(default_factory=dict)
    submissions: list[Submission] = field(default_factory=list)
    service_kwargs: list[dict] = field(default_factory=list)
    backend_requests: list[str] = field(default_factory=list)
    submit_status: str = "DONE"
    watch_path: Path | None = None
    record_at_submission: list = field(default_factory=list)
    connect_error: BaseException | None = None
    unavailable: set[str] = field(default_factory=set)
    run_errors: dict[int, BaseException] = field(default_factory=dict)
    lookup_error: BaseException | None = None

    def module(self) -> types.SimpleNamespace:
        """Return the object passed as ``runtime=`` to the script (same attribute names)."""
        return types.SimpleNamespace(QiskitRuntimeService=self._service_class(), SamplerV2=self._sampler_class())

    def _service_class(self):
        runtime = self

        class QiskitRuntimeService:
            def __init__(self, **kwargs) -> None:
                runtime.service_kwargs.append(kwargs)
                if runtime.connect_error is not None:
                    raise runtime.connect_error

            def backend(self, name: str):
                from src import qaoa

                runtime.backend_requests.append(name)
                if name in runtime.unavailable:
                    # Message of qiskit-ibm-runtime 0.52.1 for a device it cannot configure.
                    raise QiskitBackendNotFoundError(
                        f"Unable to create configuration for {name}. "
                        "This might happen for example when a backend is retired."
                    )
                return qaoa.load_fake_backend(DEVICE_TO_FAKE[name])

            def job(self, job_id: str) -> FakeJob:
                if runtime.lookup_error is not None:
                    raise runtime.lookup_error
                if job_id not in runtime.jobs:
                    raise RuntimeJobNotFound(f"Job not found: {job_id}")
                return runtime.jobs[job_id]

        return QiskitRuntimeService

    def _sampler_class(self):
        runtime = self

        class SamplerV2:
            def __init__(self, mode=None) -> None:
                self.mode = mode
                self.options = SamplerOptions()

            def run(self, pubs) -> FakeJob:
                if runtime.watch_path is not None:
                    path = runtime.watch_path
                    runtime.record_at_submission.append(json.loads(path.read_text()) if path.exists() else None)
                circuits = list(pubs)
                shots = self.options.default_shots
                number = len(runtime.submissions)
                if number in runtime.run_errors:
                    runtime.submissions.append(Submission(self.mode.name, self.options, circuits, None))
                    raise runtime.run_errors[number]
                counts = [counts_for(c, shots, seed=100 * number + k) for k, c in enumerate(circuits)]
                job = FakeJob(
                    job_id_value=f"fakejob{number:02d}",
                    status_value=runtime.submit_status,
                    result_value=primitive_result(counts, circuits[0].num_clbits),
                    error="device reported an internal error" if runtime.submit_status == "ERROR" else None,
                )
                runtime.jobs[job.job_id_value] = job
                runtime.submissions.append(Submission(self.mode.name, self.options, circuits, job))
                return job

        return SamplerV2
