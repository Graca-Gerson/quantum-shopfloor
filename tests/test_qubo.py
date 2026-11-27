"""Tests for the QUBO and Ising formulation of the overtime decision (src/qubo.py).

The checks follow the brute-force verification of a QUBO: feasible allocations keep the order
of the objective, every infeasible allocation sits above every feasible one, a wrong slack costs
at least the penalty, and the Ising energy equals the QUBO energy on all 2^11 basis states.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from src import order_book, qubo


@pytest.fixture(scope="module")
def books() -> list[order_book.Book]:
    # The first books of the batch, in seed order (the QAOA sub-batch is drawn the same way).
    return order_book.sample_books(order_book.build_context(), n_books=5)


@pytest.fixture(scope="module")
def models(books) -> list[qubo.Qubo]:
    return [qubo.from_book(b) for b in books]


TOY_VALUES = [3.0, 1.0, 2.5, 0.4, 1.7, 0.0, 2.2]
TOY_BLOCKS = [2, 1, 3, 1, 4, 2, 2]


def _all_bits(n: int) -> np.ndarray:
    """Row k holds the bits of basis state |k>, bit i = qubit i (little-endian)."""
    k = np.arange(2**n)
    return ((k[:, None] >> np.arange(n)[None, :]) & 1).astype(int)


def _reference_energy(values, blocks, capacity, weights, penalty, bits) -> float:
    """Independent statement of the objective: -v.x + lambda (b.x + w.s - C)^2."""
    n = len(values)
    x, s = np.asarray(bits[:n]), np.asarray(bits[n:])
    residual = np.dot(blocks, x) + np.dot(weights, s) - capacity
    return float(-np.dot(values, x) + penalty * residual**2)


# --- Slack encoding --------------------------------------------------------------------------


def test_slack_for_capacity_8_is_bounded_binary_1_2_4_1() -> None:
    assert qubo.slack_weights(8) == (1, 2, 4, 1)


@pytest.mark.parametrize("capacity", [1, 2, 3, 5, 7, 8, 9, 15, 16])
def test_slack_represents_every_integer_from_0_to_capacity_and_nothing_above(capacity) -> None:
    weights = qubo.slack_weights(capacity)
    sums = {int(np.dot(weights, s)) for s in itertools.product((0, 1), repeat=len(weights))}
    assert sums == set(range(capacity + 1))
    assert len(weights) == int(np.ceil(np.log2(capacity + 1)))


def test_eleven_qubits_seven_decisions_four_slack(models) -> None:
    for model in models:
        assert model.n_decision == order_book.N_ORDERS_IN_BOOK == 7
        assert model.n_qubits == 11 == qubo.N_QUBITS
        assert model.capacity == order_book.CAPACITY_BLOCKS


# --- Penalty and energy ----------------------------------------------------------------------


def test_penalty_is_1_1_times_the_sum_of_values(models) -> None:
    assert qubo.PENALTY_FACTOR == 1.1
    for model in models:
        assert model.penalty == pytest.approx(1.1 * float(np.sum(model.values)))


def test_qubo_energy_matches_the_objective_on_every_bitstring() -> None:
    model = qubo.build_qubo(TOY_VALUES, TOY_BLOCKS, capacity=8)
    bits = _all_bits(model.n_qubits)
    expected = [_reference_energy(TOY_VALUES, TOY_BLOCKS, 8, model.slack_weights, model.penalty, b) for b in bits]
    np.testing.assert_allclose(qubo.all_energies(model), expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose([qubo.qubo_energy(model, b) for b in bits[:64]], expected[:64], atol=1e-9)


def test_quadratic_matrix_is_strictly_upper_triangular(models) -> None:
    for model in models:
        assert np.allclose(np.tril(model.quadratic), 0.0)


def _decision_landscape(model: qubo.Qubo):
    """Minimum energy over the 16 slack settings for each of the 128 decision vectors."""
    energies = qubo.all_energies(model)
    n = model.n_decision
    best = np.full(2**n, np.inf)
    for k, e in enumerate(energies):
        d = k & (2**n - 1)  # decision bits are the n least significant qubits
        best[d] = min(best[d], e)
    decisions = _all_bits(n)
    used = decisions @ model.blocks
    return decisions, best, used <= model.capacity


def test_feasible_decisions_with_their_best_slack_cost_minus_their_value(models) -> None:
    for model in models:
        decisions, best, feasible = _decision_landscape(model)
        np.testing.assert_allclose(best[feasible], -(decisions[feasible] @ model.values), atol=1e-9)


def test_every_infeasible_decision_sits_above_every_feasible_one(models) -> None:
    for model in [*models, qubo.build_qubo(TOY_VALUES, TOY_BLOCKS, 8)]:
        _, best, feasible = _decision_landscape(model)
        margin = best[~feasible].min() - best[feasible].max()
        assert margin >= 0.1 * float(np.sum(model.values)) - 1e-9


def test_a_wrong_slack_costs_at_least_the_penalty(models) -> None:
    for model in models:
        energies = qubo.all_energies(model)
        bits = _all_bits(model.n_qubits)
        x, s = bits[:, : model.n_decision], bits[:, model.n_decision :]
        residual = x @ model.blocks + s @ np.asarray(model.slack_weights) - model.capacity
        objective = -(x @ model.values)
        wrong = residual != 0
        assert np.all(energies[wrong] - objective[wrong] >= model.penalty - 1e-9)
        np.testing.assert_allclose(energies[~wrong], objective[~wrong], atol=1e-9)


def test_ground_state_decodes_to_the_brute_force_optimum(books, models) -> None:
    for book, model in zip(books, models, strict=True):
        k = int(np.argmin(qubo.all_energies(model)))
        assert qubo.decision_from_index(model, k) == order_book.optimum(book).selection


# --- Ising -----------------------------------------------------------------------------------


def test_ising_is_diagonal_hermitian_with_z_and_zz_terms_only(models) -> None:
    for model in models:
        ising = qubo.to_ising(model)
        assert isinstance(ising.operator, SparsePauliOp)
        assert ising.operator.num_qubits == 11
        assert np.allclose(ising.operator.coeffs.imag, 0.0)
        for label in ising.operator.paulis.to_labels():
            assert set(label) <= {"I", "Z"} and 1 <= label.count("Z") <= 2


def test_ising_energy_equals_qubo_energy_on_all_2048_states(models) -> None:
    for model in [*models, qubo.build_qubo(TOY_VALUES, TOY_BLOCKS, 8)]:
        ising = qubo.to_ising(model)
        diagonal = ising.operator.to_matrix(sparse=True).diagonal().real + ising.offset
        np.testing.assert_allclose(diagonal, qubo.all_energies(model), atol=1e-8)


def test_qubit_order_end_to_end_with_qiskit_statevector(models) -> None:
    """Prepare |x> with X gates, read Qiskit's bitstring and energy: qubit i is variable i."""
    model = models[0]
    ising = qubo.to_ising(model)
    rng = np.random.default_rng(0)
    for _ in range(10):
        bits = rng.integers(0, 2, size=model.n_qubits)
        circuit = QuantumCircuit(model.n_qubits)
        for i in np.flatnonzero(bits):
            circuit.x(int(i))
        state = Statevector(circuit)
        (bitstring,) = state.probabilities_dict()
        assert qubo.bitstring_to_bits(bitstring) == tuple(int(b) for b in bits)
        assert qubo.bits_to_bitstring(bits) == bitstring
        energy = float(state.expectation_value(ising.operator).real) + ising.offset
        assert energy == pytest.approx(qubo.qubo_energy(model, bits), abs=1e-8)


def test_cross_check_against_qiskit_optimization(models) -> None:
    """Same energy, bitstring by bitstring, as qiskit-optimization's own QUBO and Ising."""
    from qiskit_optimization import QuadraticProgram
    from qiskit_optimization.converters import QuadraticProgramToQubo

    for model in models[:3]:
        program = QuadraticProgram("overtime")
        for i in range(model.n_decision):
            program.binary_var(f"x{i}")
        program.maximize(linear={f"x{i}": float(v) for i, v in enumerate(model.values)})
        program.linear_constraint(
            linear={f"x{i}": int(b) for i, b in enumerate(model.blocks)}, sense="<=", rhs=model.capacity
        )
        converted = QuadraticProgramToQubo(penalty=model.penalty).convert(program)
        assert converted.get_num_vars() == model.n_qubits
        operator, offset = converted.to_ising()
        theirs = operator.to_matrix(sparse=True).diagonal().real + offset
        np.testing.assert_allclose(theirs, qubo.all_energies(model), atol=1e-8)


# --- Input validation ------------------------------------------------------------------------


def test_negative_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        qubo.build_qubo([1.0, -0.1], [1, 1], capacity=2)


def test_non_integer_blocks_are_rejected() -> None:
    with pytest.raises(ValueError, match="integer"):
        qubo.build_qubo([1.0, 1.0], [1, 1.5], capacity=2)


def test_mismatched_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        qubo.build_qubo([1.0, 1.0, 2.0], [1, 1], capacity=2)


def test_capacity_must_be_a_positive_integer() -> None:
    with pytest.raises(ValueError, match="capacity"):
        qubo.build_qubo([1.0], [1], capacity=0)
