"""QAOA for the overtime decision: ideal simulation, parameter search, metrics and noisy run.

The cost Hamiltonian is the Ising form of the QUBO in :mod:`src.qubo`, divided by its largest
absolute Pauli coefficient (see :func:`prepare`). The QAOA state of depth ``p`` is::

    |gamma, beta> = U_B(beta_p) U_C(gamma_p) ... U_B(beta_1) U_C(gamma_1) H^{(x) n} |0>
    U_C(gamma) = exp(-i gamma H_C),   U_B(beta) = exp(-i beta sum_q X_q)

Parameters are always laid out as ``[gamma_1 .. gamma_p, beta_1 .. beta_p]``.

Qubit order follows :mod:`src.qubo`: qubit ``q`` is variable ``q`` (7 decisions, then 4 slack
bits); probability vectors are indexed by the basis-state integer ``k`` with
``bit q = (k >> q) & 1``.

Two simulators describe the same state. :func:`simulate` is a NumPy statevector used for the
thousands of evaluations of the parameter search (the cost layer is diagonal, so it is a phase
per basis state). :func:`build_circuit` is the Qiskit circuit used for transpilation, the noisy
simulator and the hardware. A test checks that both give the same probabilities.
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from src import data, order_book, qubo

SEED = data.SEED
P_VALUES = (1, 2, 3)
N_STARTS = 10
MAX_ITER = 300
GAMMA_RANGE = (0.0, float(np.pi))
BETA_RANGE = (0.0, float(np.pi))
N_IDEAL_BOOKS = 20
N_NOISY_OTHER_BOOKS = 5
SHOTS = 4096
P_CHOICE_FRACTION = 0.9
IDEAL_SUCCESS_MULTIPLE = 5.0
IDEAL_MIN_OPTIMUM_HITS = 10
NOISY_SUCCESS_MULTIPLE = 2.0
NOISY_MIN_FRACTION_OF_IDEAL = 0.5
FAKE_BACKENDS = ("FakeKingston", "FakeFez", "FakeMarrakesh")
FAKE_TIE_TOLERANCE = 0.05
OPTIMIZATION_LEVEL = 3
CVAR_ALPHA = 0.1
# Random guessing over the decisions: one optimum among 2^7 = 128 allocations (slack summed out).
UNIFORM_P_OPTIMUM = 1.0 / 2**order_book.N_ORDERS_IN_BOOK


@dataclass(frozen=True)
class Problem:
    """Everything the QAOA layer needs about one book.

    Attributes
    ----------
    model : qubo.Qubo
        The penalized QUBO.
    cost_operator : qiskit.quantum_info.SparsePauliOp
        Ising Hamiltonian divided by ``scale`` (largest absolute coefficient equals 1).
    scale : float
        Largest absolute Pauli coefficient of the unnormalized Ising Hamiltonian.
    cost_diagonal : numpy.ndarray
        Diagonal of ``cost_operator`` (no constant), shape ``(2**n_qubits,)``.
    decision_values : numpy.ndarray
        Value ``v.x`` of each of the ``2**n_decision`` decision vectors.
    feasible : numpy.ndarray
        Boolean mask: decision vector ``d`` respects the capacity.
    optimum : tuple of int
        Brute-force optimal decision (first in lexicographic order on ties).
    """

    model: qubo.Qubo
    cost_operator: SparsePauliOp
    scale: float
    cost_diagonal: np.ndarray
    decision_values: np.ndarray
    feasible: np.ndarray
    optimum: tuple[int, ...]

    @property
    def n_qubits(self) -> int:
        """Number of qubits (decisions plus slack bits)."""
        return self.model.n_qubits

    @property
    def optimum_index(self) -> int:
        """Integer label of the optimal decision vector (bit ``i`` = order ``i``)."""
        return int(sum(b << i for i, b in enumerate(self.optimum)))


@dataclass(frozen=True)
class OptimizationResult:
    """Best parameters found by the multi-start COBYLA search.

    Attributes
    ----------
    p : int
        QAOA depth.
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` of the best start, in radians.
    energy : float
        Objective at ``params`` (lower is better): the expected normalized energy, or the CVaR
        when the search used ``cvar_alpha``.
    start_energies : list of float
        Objective kept by every start (the better of its starting and final point), in start
        order.
    n_evaluations : int
        Total number of energy evaluations over all starts.
    n_starts : int
        Number of starting points used (random ones plus any given ones).
    best_start : int
        Position of the winning start (given starts come first).
    """

    p: int
    params: np.ndarray
    energy: float
    start_energies: list[float]
    n_evaluations: int
    n_starts: int = 0
    best_start: int = 0


@dataclass(frozen=True)
class NoisyRun:
    """Result and circuit cost of one run on the noisy simulator.

    Attributes
    ----------
    probabilities : numpy.ndarray
        Measured frequencies indexed by basis state, shape ``(2**n_qubits,)``.
    layout : list of int
        Physical qubit holding each virtual qubit at the end of the circuit.
    initial_layout : list of int
        Physical qubit assigned to each virtual qubit at the start.
    depth : int
        Depth of the transpiled circuit.
    two_qubit_gates : int
        Number of two-qubit gates after transpilation.
    simulated_qubits : int
        Qubits the simulator actually held in memory.
    active_qubits : list of int
        Physical qubits the simulator found active.
    required_memory_mb : int
        Memory the simulator reported as required, in megabytes.
    method : str
        Simulation method chosen by Aer.
    peak_rss_mb : float or None
        Peak resident memory of this process after the run, in megabytes (None on Windows).
    """

    probabilities: np.ndarray
    layout: list[int]
    initial_layout: list[int]
    depth: int
    two_qubit_gates: int
    simulated_qubits: int
    active_qubits: list[int]
    required_memory_mb: int
    method: str
    peak_rss_mb: float | None = field(default=None)


# --- Problem ---------------------------------------------------------------------------------


def prepare(model: qubo.Qubo) -> Problem:
    """Build the normalized cost Hamiltonian and the brute-force reference for one QUBO.

    Parameters
    ----------
    model : qubo.Qubo
        The penalized QUBO of a book.

    Returns
    -------
    Problem
        Normalized Hamiltonian, its diagonal, the feasible set and the optimum.

    Notes
    -----
    Dividing ``H`` by its largest coefficient only rescales ``gamma``; the ground state and the
    probabilities keep their meaning. It lets one range of starting angles suit every book,
    whose energies differ in scale (pre-registered in the plan's change log).
    """
    ising = qubo.to_ising(model)
    scale = float(np.max(np.abs(ising.operator.coeffs)))
    operator = (ising.operator / scale).simplify()
    diagonal = (qubo.all_energies(model) - ising.offset) / scale

    # Decision vectors d = 0..2^n - 1 with bit i = order i, as in qubo.decision_from_index.
    n = model.n_decision
    decisions = ((np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1).astype(int)
    values = decisions @ model.values
    feasible = decisions @ model.blocks <= model.capacity
    # Optimum: the same rule as order_book.optimum, so both always agree. Scan (x_0, ..., x_{n-1})
    # in itertools.product order and keep the first strictly better feasible allocation.
    best = None
    for x in itertools.product((0, 1), repeat=n):
        d = sum(bit << i for i, bit in enumerate(x))
        if feasible[d] and (best is None or values[d] > values[best] + 1e-12):
            best = d
    return Problem(
        model=model,
        cost_operator=operator,
        scale=scale,
        cost_diagonal=diagonal,
        decision_values=values,
        feasible=feasible,
        optimum=tuple(int(b) for b in decisions[best]),
    )


# --- Ideal simulator -------------------------------------------------------------------------


def _split(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    params = np.asarray(params, dtype=float)
    p = len(params) // 2
    return params[:p], params[p:]


def statevector(problem: Problem, params: np.ndarray) -> np.ndarray:
    """Exact QAOA statevector, indexed by basis state.

    Parameters
    ----------
    problem : Problem
        The book's normalized Hamiltonian.
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` in radians.

    Returns
    -------
    numpy.ndarray
        Complex amplitudes, shape ``(2**n_qubits,)``.
    """
    n = problem.n_qubits
    gammas, betas = _split(params)
    psi = np.full(2**n, 2 ** (-n / 2), dtype=complex)  # H on every qubit: uniform superposition
    for gamma, beta in zip(gammas, betas, strict=True):
        # Cost layer: H_C is diagonal, so exp(-i gamma H_C) is a phase on each basis state.
        psi = psi * np.exp(-1j * gamma * problem.cost_diagonal)
        # Mixer layer: exp(-i beta X) = cos(beta) I - i sin(beta) X on every qubit. The same
        # 2x2 matrix acts on each tensor axis; which axis is which qubit does not matter here.
        rx = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
        tensor = psi.reshape([2] * n)
        for axis in range(n):
            tensor = np.moveaxis(np.tensordot(rx, tensor, axes=([1], [axis])), 0, axis)
        psi = tensor.reshape(-1)
    return psi


def simulate(problem: Problem, params: np.ndarray) -> np.ndarray:
    """Exact measurement probabilities of the QAOA state.

    Parameters
    ----------
    problem : Problem
        The book's normalized Hamiltonian.
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` in radians.

    Returns
    -------
    numpy.ndarray
        Probabilities, shape ``(2**n_qubits,)``, summing to 1.
    """
    return np.abs(statevector(problem, params)) ** 2


def expected_energy(problem: Problem, params: np.ndarray) -> float:
    """Compute the expected normalized energy ``<gamma, beta| H_C |gamma, beta>``.

    Parameters
    ----------
    problem : Problem
        The book's normalized Hamiltonian.
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` in radians.

    Returns
    -------
    float
        Expected value of the normalized cost (dimensionless, constant term excluded).
    """
    return float(simulate(problem, params) @ problem.cost_diagonal)


def cvar(problem: Problem, params: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    """Conditional value at risk of the normalized energy (secondary analysis).

    CVaR_alpha is the mean energy of the lowest-energy ``alpha`` share of the probability mass
    (Barkoutsos et al., Quantum 4, 256, 2020); the state on the edge contributes the fraction
    that fits. ``alpha = 1`` gives the expected energy.

    Parameters
    ----------
    problem : Problem
        The book's normalized Hamiltonian.
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` in radians.
    alpha : float, optional
        Share of the distribution kept, in ``(0, 1]`` (default 0.1).

    Returns
    -------
    float
        CVaR of the normalized cost (dimensionless, constant term excluded).

    Raises
    ------
    ValueError
        If ``alpha`` is not in ``(0, 1]``.
    """
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    order = np.argsort(problem.cost_diagonal, kind="stable")
    probs = simulate(problem, params)[order]
    before = np.cumsum(probs) - probs  # mass of the lower-energy states already taken
    take = np.clip(alpha - before, 0.0, probs)  # how much of each state still fits in alpha
    return float(take @ problem.cost_diagonal[order] / alpha)


# --- Circuit ---------------------------------------------------------------------------------


def build_circuit(problem: Problem, p: int, measure: bool = True) -> QuantumCircuit:
    """Parameterized QAOA circuit of depth ``p`` for Qiskit.

    Parameters
    ----------
    problem : Problem
        The book's normalized Hamiltonian.
    p : int
        Number of cost-plus-mixer layers.
    measure : bool, optional
        Append a measurement of every qubit (default True).

    Returns
    -------
    qiskit.QuantumCircuit
        Circuit with parameters ``gamma[0..p-1]`` and ``beta[0..p-1]``. Bind them with
        :func:`bind_parameters`: Qiskit sorts parameters by name (``beta`` before ``gamma``),
        so a plain list passed to ``assign_parameters`` would swap the two.

    Notes
    -----
    ``RZ(theta) = exp(-i theta Z / 2)`` and ``RZZ(theta) = exp(-i theta Z Z / 2)``, so a term
    ``h Z_q`` of ``H_C`` needs ``RZ(2 gamma h)`` and ``J Z_p Z_q`` needs ``RZZ(2 gamma J)``;
    the mixer ``exp(-i beta X)`` is ``RX(2 beta)``.
    """
    n = problem.n_qubits
    gamma, beta = ParameterVector("gamma", p), ParameterVector("beta", p)
    circuit = QuantumCircuit(n, name=f"qaoa_p{p}")
    circuit.h(range(n))
    terms = [
        (label, coeff.real)
        for label, coeff in zip(problem.cost_operator.paulis.to_labels(), problem.cost_operator.coeffs, strict=True)
    ]
    for layer in range(p):
        for label, coeff in terms:
            # Pauli labels are little-endian: character -1 - q acts on qubit q.
            qubits = [q for q in range(n) if label[n - 1 - q] == "Z"]
            if len(qubits) == 1:
                circuit.rz(2 * gamma[layer] * coeff, qubits[0])
            elif len(qubits) == 2:
                circuit.rzz(2 * gamma[layer] * coeff, qubits[0], qubits[1])
        circuit.rx(2 * beta[layer], range(n))
    if measure:
        circuit.measure_all()
    return circuit


def bind_parameters(circuit: QuantumCircuit, params: np.ndarray) -> QuantumCircuit:
    """Bind ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` to a circuit from :func:`build_circuit`.

    Parameters
    ----------
    circuit : qiskit.QuantumCircuit
        Parameterized QAOA circuit.
    params : numpy.ndarray
        Angles in the project layout, in radians.

    Returns
    -------
    qiskit.QuantumCircuit
        A new circuit with every parameter bound by name.

    Raises
    ------
    ValueError
        If the number of angles does not match the circuit.
    """
    gammas, betas = _split(params)
    by_name = {f"gamma[{i}]": float(g) for i, g in enumerate(gammas)}
    by_name |= {f"beta[{i}]": float(b) for i, b in enumerate(betas)}
    if len(params) != circuit.num_parameters or set(by_name) != {q.name for q in circuit.parameters}:
        raise ValueError(f"{len(params)} angles do not match the circuit parameters {circuit.parameters}")
    return circuit.assign_parameters({q: by_name[q.name] for q in circuit.parameters})


# --- Parameter search ------------------------------------------------------------------------


def optimize(
    problem: Problem,
    p: int,
    n_starts: int = N_STARTS,
    max_iter: int = MAX_ITER,
    seed: int = SEED,
    initial_points: list[np.ndarray] | None = None,
    cvar_alpha: float | None = None,
) -> OptimizationResult:
    """Multi-start COBYLA search of the QAOA angles on the ideal simulator.

    Parameters
    ----------
    problem : Problem
        The book's normalized Hamiltonian.
    p : int
        QAOA depth.
    n_starts : int, optional
        Number of random starting points (default 10).
    max_iter : int, optional
        COBYLA iteration limit per start (default 300).
    seed : int, optional
        Seed of the random starting points (default 2026).
    initial_points : list of numpy.ndarray, optional
        Extra starting points tried before the random ones (for example the INTERP start).
    cvar_alpha : float, optional
        If given, minimize CVaR at this ``alpha`` instead of the expected energy (secondary
        analysis); ``OptimizationResult.energy`` then holds the CVaR.

    Returns
    -------
    OptimizationResult
        The start with the lowest objective (expected energy, or CVaR with ``cvar_alpha``).

    Notes
    -----
    The objective is the expected energy, the standard QAOA cost. The start is chosen by that
    energy, never by P(optimum), which would use the known answer (pre-registered).

    Starting domain. The energy satisfies ``E(gamma, beta) = E(-gamma, -beta)`` (the cost is a
    real diagonal and the initial state is real) and ``E(gamma, beta + pi) = E(gamma, beta)``
    (``exp(-i pi X)`` is a global phase). With ``gamma >= 0`` the starting ``beta`` must
    therefore cover a whole period, ``[0, pi)``; half a period misses the minima, which for this
    sign convention lie at ``beta`` in ``(pi/2, pi)``. With ``H_C`` normalized to a unit largest
    coefficient, ``gamma`` in ``[0, pi]`` contains every minimum found on a fine grid.

    Each start keeps the better of its starting point and COBYLA's final point, so a search
    started from a known point is never worse than that point.
    """

    def objective(x: np.ndarray) -> float:
        return expected_energy(problem, x) if cvar_alpha is None else cvar(problem, x, cvar_alpha)

    rng = np.random.default_rng(seed)
    given = [np.asarray(x, dtype=float) for x in (initial_points or [])]
    randoms = [
        np.concatenate([rng.uniform(*GAMMA_RANGE, size=p), rng.uniform(*BETA_RANGE, size=p)]) for _ in range(n_starts)
    ]
    best: tuple[float, np.ndarray, int] | None = None
    finals: list[float] = []
    evaluations = 0
    for position, x0 in enumerate(given + randoms):
        res = minimize(objective, x0, method="COBYLA", options={"maxiter": max_iter})
        evaluations += int(res.nfev)
        candidates = [(objective(res.x), np.asarray(res.x, dtype=float)), (objective(x0), x0)]
        energy, params = min(candidates, key=lambda c: c[0])
        finals.append(energy)
        if best is None or energy < best[0]:
            best = (energy, params, position)
    return OptimizationResult(
        p=p,
        params=best[1],
        energy=best[0],
        start_energies=finals,
        n_evaluations=evaluations,
        n_starts=len(given) + len(randoms),
        best_start=best[2],
    )


def interp_start(params: np.ndarray) -> np.ndarray:
    """INTERP starting point for depth ``p + 1`` from optimal angles at depth ``p``.

    Linear interpolation of the angle schedule (Zhou et al., Phys. Rev. X 10, 021067, 2020)::

        gamma'_i = ((i - 1) / p) gamma_{i-1} + ((p - i + 1) / p) gamma_i,   i = 1 .. p + 1

    with ``gamma_0 = gamma_{p+1} = 0``, and the same for ``beta``.

    Parameters
    ----------
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` at depth ``p``.

    Returns
    -------
    numpy.ndarray
        ``[gamma'_1 .. gamma'_{p+1}, beta'_1 .. beta'_{p+1}]``.
    """

    def extend(angles: np.ndarray) -> np.ndarray:
        p = len(angles)
        padded = np.concatenate([[0.0], angles, [0.0]])  # gamma_0 = gamma_{p+1} = 0
        i = np.arange(1, p + 2)
        return (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]

    gammas, betas = _split(params)
    return np.concatenate([extend(gammas), extend(betas)])


def padded_start(params: np.ndarray) -> np.ndarray:
    """Angles of depth ``p`` extended to ``p + 1`` with a last layer of zero angles.

    A layer with ``gamma = beta = 0`` is the identity, so this point has exactly the energy of
    the depth-``p`` solution. Started from it, the search at ``p + 1`` can only match or improve
    depth ``p``.

    Parameters
    ----------
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]``.

    Returns
    -------
    numpy.ndarray
        ``[gamma_1 .. gamma_p, 0, beta_1 .. beta_p, 0]``.
    """
    gammas, betas = _split(params)
    return np.concatenate([gammas, [0.0], betas, [0.0]])


def optimize_depths(
    problem: Problem, p_values: tuple[int, ...] = P_VALUES, seed: int = SEED, cvar_alpha: float | None = None
) -> dict[int, OptimizationResult]:
    """Optimize every depth, also starting from INTERP and from the padded previous angles.

    Parameters
    ----------
    problem : Problem
        The book's normalized Hamiltonian.
    p_values : tuple of int, optional
        Consecutive depths, in increasing order (default ``(1, 2, 3)``).
    seed : int, optional
        Seed of the random starting points (default 2026).
    cvar_alpha : float, optional
        Minimize CVaR at this ``alpha`` instead of the expected energy (secondary analysis).

    Returns
    -------
    dict of int to OptimizationResult
        Best result per depth. Depth ``p + 1`` contains depth ``p`` as a special case. The
        padded start (exactly the previous energy) together with the rule that each start keeps
        its better point guarantees the best energy never increases with depth; INTERP (Zhou et
        al., 2020) and the random starts look for something better. A test checks it.
    """
    results: dict[int, OptimizationResult] = {}
    previous: OptimizationResult | None = None
    for p in p_values:
        extra = [interp_start(previous.params), padded_start(previous.params)] if previous is not None else None
        previous = results[p] = optimize(problem, p, seed=seed, initial_points=extra, cvar_alpha=cvar_alpha)
    return results


# --- Metrics ---------------------------------------------------------------------------------


def decision_marginals(problem: Problem, probabilities: np.ndarray) -> np.ndarray:
    """Probability of each decision vector, summed over the slack bits.

    Parameters
    ----------
    problem : Problem
        The book.
    probabilities : numpy.ndarray
        Probabilities indexed by basis state.

    Returns
    -------
    numpy.ndarray
        Shape ``(2**n_decision,)``; the decision bits are the lowest qubits, so the decision
        index of basis state ``k`` is ``k mod 2**n_decision``.
    """
    n = problem.model.n_decision
    return np.asarray(probabilities).reshape(-1, 2**n).sum(axis=0)


def metrics(
    problem: Problem, probabilities: np.ndarray, seed: int = SEED, shots: int = SHOTS, resample: bool = True
) -> dict:
    """Pre-registered QAOA metrics of one distribution.

    Parameters
    ----------
    problem : Problem
        The book.
    probabilities : numpy.ndarray
        Probabilities (or measured frequencies) indexed by basis state.
    seed : int, optional
        Seed of the sample used for the best-sample ratio.
    shots : int, optional
        Size of that sample (default 4096).
    resample : bool, optional
        True for exact probabilities (ideal layer): the best sample comes from ``shots`` draws.
        False for measured frequencies (noisy layer, hardware): the best sample is the best
        feasible allocation actually observed.

    Returns
    -------
    dict
        ``p_optimum``, ``p_feasible``, ``decision`` (most probable feasible allocation),
        ``decision_value``, ``decision_is_optimum``, ``decision_ratio`` (its value over the
        optimum) and ``best_sample_ratio`` (best feasible value in the sample over the optimum).
    """
    marginal = decision_marginals(problem, probabilities)
    optimum_value = problem.decision_values[problem.optimum_index]
    feasible_ids = np.flatnonzero(problem.feasible)
    decision = int(feasible_ids[np.argmax(marginal[feasible_ids])])
    if resample:
        rng = np.random.default_rng(seed)
        p = np.clip(marginal, 0, None)
        sample = rng.choice(len(marginal), size=shots, p=p / p.sum())
    else:
        sample = np.flatnonzero(marginal > 0)  # every decision that was measured at least once
    feasible_sample = sample[problem.feasible[sample]]
    best_sample = problem.decision_values[feasible_sample].max() if len(feasible_sample) else 0.0

    def ratio(value: float) -> float:
        return float(value / optimum_value) if optimum_value > 0 else 1.0

    return {
        "p_optimum": float(marginal[problem.optimum_index]),
        "p_feasible": float(marginal[problem.feasible].sum()),
        "decision": list(qubo.decision_from_index(problem.model, decision)),
        "decision_value": float(problem.decision_values[decision]),
        "decision_is_optimum": bool(decision == problem.optimum_index),
        "decision_ratio": ratio(problem.decision_values[decision]),
        "best_sample_ratio": ratio(best_sample),
    }


def mean_blocks(problem: Problem, probabilities: np.ndarray) -> float:
    """Compute how many overtime blocks a measured allocation asks for on average, fitting or not.

    Parameters
    ----------
    problem : Problem
        The book.
    probabilities : numpy.ndarray
        Probabilities (or measured frequencies) indexed by basis state.

    Returns
    -------
    float
        ``sum_d P(d) * (b . d)`` over the ``2**n_decision`` decision vectors ``d`` (slack bits
        summed out, since they ask for no block). Uniform guessing gives half of ``sum_i b_i``.

    Notes
    -----
    It shows how P(feasible) rises: a distribution that leans to allocations asking for fewer
    blocks fits the capacity more often without placing more weight on the valuable orders.
    """
    n = problem.model.n_decision
    decisions = (np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1  # bit i = order i
    return float(decision_marginals(problem, probabilities) @ (decisions @ problem.model.blocks))


def uniform_baseline(problem: Problem) -> dict:
    """Metrics of uniform random guessing over the decisions.

    Parameters
    ----------
    problem : Problem
        The book.

    Returns
    -------
    dict
        ``p_optimum = 1 / 2**n_decision`` and ``p_feasible`` = feasible share of the decisions.
    """
    return {"p_optimum": 1.0 / len(problem.feasible), "p_feasible": float(problem.feasible.mean())}


def counts_to_probabilities(counts: dict[str, int], n_qubits: int) -> np.ndarray:
    """Turn Qiskit counts into frequencies indexed by basis state.

    Parameters
    ----------
    counts : dict of str to int
        Qiskit bitstrings (qubit 0 rightmost) and their counts.
    n_qubits : int
        Number of measured qubits.

    Returns
    -------
    numpy.ndarray
        Frequencies, shape ``(2**n_qubits,)``.
    """
    probs = np.zeros(2**n_qubits)
    for bitstring, count in counts.items():
        probs[int(bitstring.replace(" ", ""), 2)] += count  # int(s, 2) reads qubit 0 as the lowest bit
    return probs / probs.sum()


# --- Pre-registered rules --------------------------------------------------------------------


def choose_p(median_p_optimum: dict[int, float]) -> int:
    """Smallest depth whose median P(optimum) is at least 90 % of the best median.

    Parameters
    ----------
    median_p_optimum : dict of int to float
        Median ideal P(optimum) over the sub-batch for each depth.

    Returns
    -------
    int
        The chosen ``p``. A smaller ``p`` always has fewer two-qubit gates, so taking the
        smallest qualifying depth also applies the plan's tie rule.
    """
    best = max(median_p_optimum.values())
    return min(p for p, m in median_p_optimum.items() if m >= P_CHOICE_FRACTION * best)


def verdict_ideal(p_optimum: list[float], feasible_gain: list[float], hits: int) -> str:
    """Ideal-layer verdict from the plan's table.

    Parameters
    ----------
    p_optimum : list of float
        P(optimum) of each book.
    feasible_gain : list of float
        P(feasible) minus the book's uniform feasible share, for each book.
    hits : int
        Books where the QAOA decision equals the optimum.

    Returns
    -------
    str
        ``"success"``, ``"partial success"`` or ``"failure"``.
    """
    uniform = UNIFORM_P_OPTIMUM
    median = float(np.median(p_optimum))
    if median <= uniform:
        return "failure"
    if median >= IDEAL_SUCCESS_MULTIPLE * uniform and np.median(feasible_gain) > 0 and hits >= IDEAL_MIN_OPTIMUM_HITS:
        return "success"
    return "partial success"


def verdict_noisy(p_optimum: list[float], fraction_of_ideal: list[float]) -> str:
    """Noisy-layer (and hardware) verdict from the plan's table.

    Parameters
    ----------
    p_optimum : list of float
        Noisy P(optimum) of each book.
    fraction_of_ideal : list of float
        Noisy P(optimum) divided by ideal P(optimum), for each book.

    Returns
    -------
    str
        ``"success"``, ``"partial success"`` or ``"failure"``.
    """
    uniform = UNIFORM_P_OPTIMUM
    median = float(np.median(p_optimum))
    if median <= uniform:
        return "failure"
    if median >= NOISY_SUCCESS_MULTIPLE * uniform and np.median(fraction_of_ideal) >= NOISY_MIN_FRACTION_OF_IDEAL:
        return "success"
    return "partial success"


def noisy_book_indices(showcase: int) -> list[int]:
    """Books for the noisy layer: the showcase, then the first five other books.

    Parameters
    ----------
    showcase : int
        Index of the showcase book in the batch.

    Returns
    -------
    list of int
        Six distinct book indices, the showcase first.
    """
    others = [i for i in range(N_IDEAL_BOOKS) if i != showcase][:N_NOISY_OTHER_BOOKS]
    return [showcase, *others]


# --- Fake backend and noisy layer ------------------------------------------------------------


def load_fake_backend(name: str):
    """Instantiate a fake IBM backend by class name.

    Parameters
    ----------
    name : str
        One of ``FAKE_BACKENDS``.

    Returns
    -------
    qiskit_ibm_runtime.fake_provider.fake_backend.FakeBackendV2
        The fake backend with its calibration snapshot.
    """
    from qiskit_ibm_runtime import fake_provider

    return getattr(fake_provider, name)()


def calibration_summary(backend) -> dict:
    """Median CZ and readout errors of a backend, from its own calibration data.

    Parameters
    ----------
    backend : qiskit.providers.BackendV2
        A fake backend (calibration snapshot) or a real one (latest calibration).

    Returns
    -------
    dict
        ``median_cz_error`` (over all couplers), ``median_readout_error`` (over all qubits),
        ``n_couplers``, ``num_qubits`` and ``backend_name``.
    """
    cz = [p.error for p in backend.target["cz"].values() if p is not None and p.error is not None]
    readout = [p.error for p in backend.target["measure"].values() if p is not None and p.error is not None]
    return {
        "backend_name": backend.name,
        "num_qubits": int(backend.num_qubits),
        "n_couplers": len(cz),
        "median_cz_error": float(np.median(cz)),
        "median_readout_error": float(np.median(readout)),
    }


def fake_backend_summaries() -> dict[str, dict]:
    """Calibration summary of each fake candidate in ``FAKE_BACKENDS``.

    Returns
    -------
    dict
        Name of each fake backend class mapped to :func:`calibration_summary`.
    """
    return {name: calibration_summary(load_fake_backend(name)) for name in FAKE_BACKENDS}


def choose_fake_backend(summaries: dict[str, dict]) -> str:
    """Pre-registered choice: lowest median CZ error; within 5 %, lowest median readout error.

    Parameters
    ----------
    summaries : dict
        Output of :func:`fake_backend_summaries` (or the same keys).

    Returns
    -------
    str
        Name of the chosen backend.
    """
    best_cz = min(s["median_cz_error"] for s in summaries.values())
    tied = [n for n, s in summaries.items() if s["median_cz_error"] <= best_cz * (1 + FAKE_TIE_TOLERANCE)]
    return min(tied, key=lambda n: summaries[n]["median_readout_error"])


def transpile_for(circuit: QuantumCircuit, backend, seed: int = SEED) -> QuantumCircuit:
    """Transpile with the preset pass manager at ``OPTIMIZATION_LEVEL`` and a fixed seed.

    Parameters
    ----------
    circuit : qiskit.QuantumCircuit
        Bound circuit with measurements.
    backend : qiskit.providers.BackendV2
        Target backend (fake or real).
    seed : int, optional
        Transpiler seed (default 2026).

    Returns
    -------
    qiskit.QuantumCircuit
        Circuit in the backend's native gates (CZ, RZ, SX, X) on physical qubits.

    Notes
    -----
    Level 3 searches layouts that avoid noisy couplers and cancels gates aggressively; the
    QUBO couples every pair of qubits, so routing on the heavy-hex lattice adds swaps, and the
    resulting depth and CZ count are the explanation of the noisy results.
    """
    return transpile(circuit, backend, optimization_level=OPTIMIZATION_LEVEL, seed_transpiler=seed)


def _peak_rss_mb() -> float | None:
    if sys.platform.startswith("win"):
        return None
    import resource  # Unix only, so imported here: the module must still load on Windows

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KiB on Linux


def run_noisy(problem: Problem, params: np.ndarray, backend, shots: int = SHOTS, seed: int = SEED) -> NoisyRun:
    """Run the bound QAOA circuit on Aer with the fake backend's noise model.

    Parameters
    ----------
    problem : Problem
        The book.
    params : numpy.ndarray
        ``[gamma_1 .. gamma_p, beta_1 .. beta_p]`` found on the ideal simulator.
    backend : qiskit.providers.BackendV2
        Fake backend whose calibration defines the noise.
    shots : int, optional
        Number of shots (default 4096).
    seed : int, optional
        Seed of the transpiler and the simulator (default 2026).

    Returns
    -------
    NoisyRun
        Frequencies plus layout, depth, two-qubit gate count and memory use.

    Notes
    -----
    The transpiled circuit lives on 156 physical qubits, but Aer drops idle qubits before
    simulating, so only the 11 active ones are held in memory (an 11-qubit density matrix,
    about 64 MB). A test asserts this.
    """
    from qiskit_aer import AerSimulator

    p = len(params) // 2
    bound = bind_parameters(build_circuit(problem, p), np.asarray(params, dtype=float))
    compiled = transpile_for(bound, backend, seed=seed)
    simulator = AerSimulator.from_backend(backend)
    result = simulator.run(compiled, shots=shots, seed_simulator=seed).result()
    meta = result.results[0].metadata
    layout = compiled.layout
    return NoisyRun(
        probabilities=counts_to_probabilities(result.get_counts(), problem.n_qubits),
        layout=[int(q) for q in layout.final_index_layout()],
        initial_layout=[int(q) for q in layout.initial_index_layout(filter_ancillas=True)],
        depth=int(compiled.depth()),
        two_qubit_gates=int(sum(1 for inst in compiled.data if inst.operation.num_qubits == 2)),
        simulated_qubits=int(meta["num_qubits"]),
        active_qubits=[int(q) for q in meta.get("active_input_qubits", [])],
        required_memory_mb=int(meta.get("required_memory_mb", 0)),
        method=str(meta.get("method", "")),
        peak_rss_mb=_peak_rss_mb(),
    )
