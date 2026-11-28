"""Tests for the QAOA layer (src/qaoa.py): simulator, circuit, metrics, rules and noisy run."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from src import order_book, qaoa, qubo

TOY_VALUES = [3.0, 1.0, 2.5, 0.4, 1.7, 0.3, 2.2]
TOY_BLOCKS = [2, 1, 3, 1, 4, 2, 2]


@pytest.fixture(scope="module")
def books() -> list[order_book.Book]:
    return order_book.sample_books(order_book.build_context(), n_books=14)


@pytest.fixture(scope="module")
def toy() -> qaoa.Problem:
    return qaoa.prepare(qubo.build_qubo(TOY_VALUES, TOY_BLOCKS, capacity=8))


# --- Problem and simulator -------------------------------------------------------------------


def test_problem_knows_the_brute_force_optimum_and_feasible_set(books) -> None:
    for book in books:
        problem = qaoa.prepare(qubo.from_book(book))
        assert problem.optimum == order_book.optimum(book).selection
        assert problem.feasible.shape == (128,)
        used = np.array([np.dot(qubo.decision_from_index(problem.model, d), book.orders["blocks"]) for d in range(128)])
        np.testing.assert_array_equal(problem.feasible, used <= book.capacity_blocks)


def test_hamiltonian_is_normalized_to_unit_largest_coefficient(toy) -> None:
    assert np.max(np.abs(toy.cost_operator.coeffs)) == pytest.approx(1.0)
    assert toy.scale == pytest.approx(np.max(np.abs(qubo.to_ising(toy.model).operator.coeffs)))


def test_zero_angles_give_the_uniform_distribution(toy) -> None:
    probs = qaoa.simulate(toy, np.zeros(4))
    np.testing.assert_allclose(probs, np.full(2048, 1 / 2048), atol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_numpy_simulator_matches_the_qiskit_circuit(toy, p) -> None:
    """The fast simulator used for optimization and the circuit sent to Qiskit are the same QAOA."""
    rng = np.random.default_rng(p)
    params = rng.uniform(0, np.pi, size=2 * p)
    ours = qaoa.simulate(toy, params)
    circuit = qaoa.bind_parameters(qaoa.build_circuit(toy, p, measure=False), params)
    theirs = Statevector(circuit).probabilities()  # index k = basis state |k>, qubit 0 least significant
    np.testing.assert_allclose(ours, theirs, atol=1e-10)
    assert ours.sum() == pytest.approx(1.0)


def test_circuit_structure(toy) -> None:
    p = 2
    circuit = qaoa.build_circuit(toy, p)
    ops = circuit.count_ops()
    n_zz = sum(1 for label in toy.cost_operator.paulis.to_labels() if label.count("Z") == 2)
    n_z = sum(1 for label in toy.cost_operator.paulis.to_labels() if label.count("Z") == 1)
    assert circuit.num_qubits == 11 and circuit.num_parameters == 2 * p
    assert ops["h"] == 11 and ops["rx"] == 11 * p
    assert ops["rzz"] == n_zz * p and ops["rz"] == n_z * p
    assert ops["measure"] == 11


def test_binding_puts_gammas_first_whatever_the_qiskit_parameter_order(toy) -> None:
    circuit = qaoa.build_circuit(toy, 2, measure=False)
    assert [q.name for q in circuit.parameters][0] == "beta[0]"  # why a plain list would swap them
    bound = qaoa.bind_parameters(circuit, np.array([0.1, 0.2, 0.3, 0.4]))
    rx = [inst.operation.params[0] for inst in bound.data if inst.operation.name == "rx"]
    assert float(rx[0]) == pytest.approx(2 * 0.3) and float(rx[-1]) == pytest.approx(2 * 0.4)
    with pytest.raises(ValueError, match="do not match"):
        qaoa.bind_parameters(circuit, np.array([0.1, 0.2]))


# --- Optimization ----------------------------------------------------------------------------


def test_optimization_is_reproducible_and_improves_on_the_starting_energy(toy) -> None:
    first = qaoa.optimize(toy, p=1, n_starts=3, max_iter=60, seed=7)
    second = qaoa.optimize(toy, p=1, n_starts=3, max_iter=60, seed=7)
    np.testing.assert_allclose(first.params, second.params)
    assert first.energy == second.energy
    assert first.energy < qaoa.expected_energy(toy, np.zeros(2))  # better than uniform guessing
    assert first.energy == min(first.start_energies)


def test_energy_symmetry_that_sets_the_starting_domain(toy) -> None:
    """E(g, b) = E(-g, -b) and E(g, b + pi) = E(g, b): with g >= 0, one full period of b is needed."""
    x = np.array([0.3, 0.4])
    assert qaoa.expected_energy(toy, -x) == pytest.approx(qaoa.expected_energy(toy, x))
    assert qaoa.expected_energy(toy, x + [0, np.pi]) == pytest.approx(qaoa.expected_energy(toy, x))
    assert qaoa.BETA_RANGE == (0.0, pytest.approx(np.pi))


def test_p1_search_reaches_the_grid_minimum(books) -> None:
    """The multi-point search must find the best p = 1 angles that a fine grid finds.

    Book 3 of the batch is where the first run stopped at -0.05 against a true minimum of
    -1.47, because every starting beta lay in the half of the landscape without good minima.
    """
    problem = qaoa.prepare(qubo.from_book(books[3]))
    gammas = np.linspace(0.001, np.pi, 200)
    betas = np.linspace(0.0, np.pi, 60, endpoint=False)
    grid = min(qaoa.expected_energy(problem, np.array([g, b])) for g in gammas for b in betas)
    assert qaoa.optimize(problem, p=1).energy <= grid + 1e-3


def test_interp_initialization_follows_zhou_et_al() -> None:
    # p = 1 -> 2: both new angles equal the old one.
    np.testing.assert_allclose(qaoa.interp_start(np.array([0.4, 0.2])), [0.4, 0.4, 0.2, 0.2])
    # p = 2 -> 3: [g1, (g1 + g2)/2, g2] and the same for beta.
    np.testing.assert_allclose(qaoa.interp_start(np.array([0.2, 0.6, 0.1, 0.3])), [0.2, 0.4, 0.6, 0.1, 0.2, 0.3])


def test_best_energy_does_not_increase_with_depth(toy, books) -> None:
    """P + 1 contains p as a special case, so a working search never gets worse with depth."""
    # Book 13 is where INTERP plus random starts still ended 0.004 higher at p = 3 than at p = 2.
    for problem in (toy, qaoa.prepare(qubo.from_book(books[13]))):
        results = qaoa.optimize_depths(problem)
        energies = [results[p].energy for p in qaoa.P_VALUES]
        assert all(later <= earlier + 1e-12 for earlier, later in itertools.pairwise(energies)), energies
        assert results[2].n_starts == qaoa.N_STARTS + 2  # INTERP, the padded previous angles, the random ones


def test_padded_start_reproduces_the_previous_depth_exactly(toy) -> None:
    previous = np.array([0.3, 2.7])
    padded = qaoa.padded_start(previous)
    np.testing.assert_allclose(padded, [0.3, 0.0, 2.7, 0.0])
    assert qaoa.expected_energy(toy, padded) == pytest.approx(qaoa.expected_energy(toy, previous), abs=1e-12)


def test_parameter_vector_layout_is_gammas_then_betas(toy) -> None:
    result = qaoa.optimize(toy, p=2, n_starts=1, max_iter=10, seed=1)
    assert result.params.shape == (4,)
    assert result.p == 2


# --- Metrics ---------------------------------------------------------------------------------


def test_metrics_of_a_point_mass_on_the_ground_state(toy) -> None:
    probs = np.zeros(2048)
    probs[int(np.argmin(qubo.all_energies(toy.model)))] = 1.0
    m = qaoa.metrics(toy, probs, seed=0)
    assert m["p_optimum"] == pytest.approx(1.0) and m["p_feasible"] == pytest.approx(1.0)
    assert tuple(m["decision"]) == toy.optimum and m["decision_is_optimum"]
    assert m["decision_ratio"] == pytest.approx(1.0) and m["best_sample_ratio"] == pytest.approx(1.0)


def test_metrics_of_the_uniform_distribution_equal_the_baseline(toy) -> None:
    m = qaoa.metrics(toy, np.full(2048, 1 / 2048), seed=0)
    base = qaoa.uniform_baseline(toy)
    assert base["p_optimum"] == pytest.approx(qaoa.UNIFORM_P_OPTIMUM)
    assert m["p_optimum"] == pytest.approx(base["p_optimum"])
    assert m["p_feasible"] == pytest.approx(base["p_feasible"]) == pytest.approx(toy.feasible.mean())


def test_decision_ignores_a_more_probable_infeasible_allocation(toy) -> None:
    infeasible = int(np.flatnonzero(~toy.feasible)[0])
    feasible = int(np.flatnonzero(toy.feasible)[3])
    probs = np.zeros(2048)
    probs[infeasible] = 0.7  # slack bits all zero: index = decision index
    probs[feasible] = 0.3
    m = qaoa.metrics(toy, probs, seed=0)
    assert tuple(m["decision"]) == qubo.decision_from_index(toy.model, feasible)
    assert m["p_feasible"] == pytest.approx(0.3)


def test_mean_blocks_of_the_uniform_distribution_is_half_of_all_blocks(toy) -> None:
    # Each order is in half of the allocations, so random guessing asks for half the blocks.
    assert qaoa.mean_blocks(toy, np.full(2048, 1 / 2048)) == pytest.approx(toy.model.blocks.sum() / 2)


def test_mean_blocks_counts_only_the_decision_bits(toy) -> None:
    decision = 0b0000101  # orders 0 and 2
    probs = np.zeros(2048)
    probs[decision + (0b1011 << toy.model.n_decision)] = 1.0  # slack bits set: they ask for no block
    assert qaoa.mean_blocks(toy, probs) == pytest.approx(toy.model.blocks[0] + toy.model.blocks[2])


def test_counts_are_read_in_qubit_order(toy) -> None:
    bits = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # only qubit 0 is 1
    probs = qaoa.counts_to_probabilities({qubo.bits_to_bitstring(bits): 30, "0" * 11: 10}, n_qubits=11)
    assert probs[1] == pytest.approx(0.75) and probs[0] == pytest.approx(0.25)


# --- Pre-registered rules --------------------------------------------------------------------


def test_choice_of_p_is_the_smallest_within_90_percent_of_the_best() -> None:
    assert qaoa.choose_p({1: 0.03, 2: 0.05, 3: 0.052}) == 2
    assert qaoa.choose_p({1: 0.05, 2: 0.05, 3: 0.04}) == 1
    assert qaoa.choose_p({1: 0.01, 2: 0.02, 3: 0.10}) == 3


def test_ideal_verdict_follows_the_plan_table() -> None:
    u = qaoa.UNIFORM_P_OPTIMUM
    assert qaoa.verdict_ideal([6 * u] * 20, [0.1] * 20, hits=10) == "success"
    assert qaoa.verdict_ideal([6 * u] * 20, [0.1] * 20, hits=9) == "partial success"
    assert qaoa.verdict_ideal([6 * u] * 20, [-0.1] * 20, hits=15) == "partial success"
    assert qaoa.verdict_ideal([2 * u] * 20, [0.1] * 20, hits=15) == "partial success"
    assert qaoa.verdict_ideal([u] * 20, [0.1] * 20, hits=20) == "failure"


def test_noisy_verdict_follows_the_plan_table() -> None:
    u = qaoa.UNIFORM_P_OPTIMUM
    assert qaoa.verdict_noisy([3 * u] * 6, [0.6] * 6) == "success"
    assert qaoa.verdict_noisy([3 * u] * 6, [0.4] * 6) == "partial success"
    assert qaoa.verdict_noisy([1.5 * u] * 6, [0.9] * 6) == "partial success"
    assert qaoa.verdict_noisy([0.9 * u] * 6, [0.9] * 6) == "failure"


def test_noisy_books_are_the_showcase_plus_five_other_books() -> None:
    assert qaoa.noisy_book_indices(showcase=1) == [1, 0, 2, 3, 4, 5]
    assert qaoa.noisy_book_indices(showcase=9) == [9, 0, 1, 2, 3, 4]


# --- Fake backend and noisy layer ------------------------------------------------------------


def test_fake_backend_rule_lowest_median_cz_then_readout_within_5_percent() -> None:
    summaries = {
        "A": {"median_cz_error": 0.0030, "median_readout_error": 0.010},
        "B": {"median_cz_error": 0.0020, "median_readout_error": 0.012},
        "C": {"median_cz_error": 0.0021, "median_readout_error": 0.008},
    }
    assert qaoa.choose_fake_backend(summaries) == "C"  # B and C tie within 5 %, C reads better
    summaries["C"]["median_cz_error"] = 0.0025
    assert qaoa.choose_fake_backend(summaries) == "B"


def test_calibration_summary_reads_the_fake_snapshot() -> None:
    summaries = qaoa.fake_backend_summaries()
    assert set(summaries) == set(qaoa.FAKE_BACKENDS)
    for s in summaries.values():
        assert 0 < s["median_cz_error"] < 0.05 and 0 < s["median_readout_error"] < 0.1
        assert s["num_qubits"] == 156 and s["n_couplers"] > 100


def test_noisy_run_simulates_only_the_active_qubits_with_bounded_memory(toy) -> None:
    backend = qaoa.load_fake_backend(qaoa.choose_fake_backend(qaoa.fake_backend_summaries()))
    run = qaoa.run_noisy(toy, np.array([0.3, 0.4]), backend, shots=256, seed=1)
    assert run.simulated_qubits <= 11 and len(run.active_qubits) <= 11
    assert run.required_memory_mb <= 256  # an 11-qubit density matrix is 64 MB; 156 qubits would not fit
    assert len(run.layout) == 11 and len(set(run.layout)) == 11
    assert run.two_qubit_gates > 0 and run.depth > 0
    assert run.probabilities.sum() == pytest.approx(1.0)


# --- Secondary analysis: CVaR objective ------------------------------------------------------


def _reference_cvar(energies: np.ndarray, probabilities: np.ndarray, alpha: float) -> float:
    """Mean energy of the lowest-energy alpha share of the probability mass (fractional edge)."""
    order = np.argsort(energies, kind="stable")
    mass, total = 0.0, 0.0
    for k in order:
        take = min(probabilities[k], alpha - mass)
        if take <= 0:
            break
        total += take * energies[k]
        mass += take
    return total / alpha


def test_cvar_with_alpha_one_is_the_expected_energy(toy) -> None:
    x = np.array([0.3, 2.7])
    assert qaoa.cvar(toy, x, alpha=1.0) == pytest.approx(qaoa.expected_energy(toy, x), abs=1e-12)


def test_cvar_matches_the_definition(toy) -> None:
    x = np.array([0.4, 2.8, 0.2, 2.9])
    reference = _reference_cvar(toy.cost_diagonal, qaoa.simulate(toy, x), 0.1)
    assert qaoa.cvar(toy, x, alpha=0.1) == pytest.approx(reference, abs=1e-12)
    uniform = _reference_cvar(toy.cost_diagonal, np.full(2048, 1 / 2048), 0.1)
    assert qaoa.cvar(toy, np.zeros(2), alpha=0.1) == pytest.approx(uniform, abs=1e-12)
    assert qaoa.CVAR_ALPHA == 0.1


def test_cvar_search_never_gets_worse_with_depth(toy) -> None:
    results = qaoa.optimize_depths(toy, cvar_alpha=qaoa.CVAR_ALPHA)
    values = [results[p].energy for p in qaoa.P_VALUES]
    assert all(later <= earlier + 1e-12 for earlier, later in itertools.pairwise(values)), values
    x = results[1].params
    assert results[1].energy == pytest.approx(qaoa.cvar(toy, x, qaoa.CVAR_ALPHA))


def test_uniform_baseline_follows_the_book_size() -> None:
    assert qaoa.UNIFORM_P_OPTIMUM == pytest.approx(1 / 2**order_book.N_ORDERS_IN_BOOK)


def test_uniform_baseline_of_every_real_book_equals_the_constant(books) -> None:
    # uniform_baseline derives the value from each book (so it stays right for any book size);
    # on the real seven-order books it must agree with the constant the verdicts use.
    for book in books[: qaoa.N_IDEAL_BOOKS]:
        problem = qaoa.prepare(qubo.from_book(book))
        assert qaoa.uniform_baseline(problem)["p_optimum"] == qaoa.UNIFORM_P_OPTIMUM


def test_no_hand_typed_uniform_probability_remains() -> None:
    # The uniform P(optimum) is written once, as qaoa.UNIFORM_P_OPTIMUM; a hand-typed copy of the
    # value would silently go stale if the book size changed.
    literal = re.compile(r"\b1\s*/\s*128\b|\b1\s*/\s*2\s*\*\*\s*7\b|\b0\.0078125\b")
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for folder in ("src", "scripts", "tests", "notebooks", "app"):
        for path in sorted((root / folder).rglob("*")):
            if path.suffix in {".py", ".ipynb"} and "__pycache__" not in path.parts:
                text = path.read_text(encoding="utf-8")
                if path.suffix == ".ipynb":  # code cells only; outputs and prose may quote the value
                    text = "\n".join(
                        "".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "code"
                    )
                if literal.search(text):
                    offenders.append(path.relative_to(root).as_posix())
    assert offenders == []


def test_best_sample_of_measured_counts_uses_the_observed_shots(toy) -> None:
    """For measured frequencies the best sample is the best feasible allocation actually observed."""
    feasible = np.flatnonzero(toy.feasible)
    worst = int(feasible[np.argmin(toy.decision_values[feasible])])
    best = int(feasible[np.argmax(toy.decision_values[feasible])])
    probs = np.zeros(2048)
    probs[worst] = 1 - 1e-6  # the optimum appears with a tiny frequency that a resample would miss
    probs[best] = 1e-6
    measured = qaoa.metrics(toy, probs, seed=0, resample=False)
    assert measured["best_sample_ratio"] == pytest.approx(1.0)
    resampled = qaoa.metrics(toy, probs, seed=0)
    assert resampled["best_sample_ratio"] < 1.0
