"""QUBO and Ising formulation of the overtime decision.

The decision: give overtime to a subset of the 7 orders in today's book so that the total
value (expected cost of delay avoided) is as large as possible, without using more than the
available overtime blocks. As a constrained binary problem::

    maximize    sum_i v_i x_i
    subject to  sum_i b_i x_i <= C,      x_i in {0, 1}

where ``v_i`` is the value of order ``i`` (cost units), ``b_i`` its overtime blocks (integer,
2-hour blocks) and ``C`` the capacity in blocks.

The inequality becomes an equality with binary slack bits ``s_k`` and integer weights ``w_k``
(bounded binary encoding, so the slack covers exactly 0..C), and the equality is added to the
objective as a quadratic penalty. The QUBO to *minimize* is::

    E(x, s) = - sum_i v_i x_i + lambda * (sum_i b_i x_i + sum_k w_k s_k - C)^2

with ``lambda = PENALTY_FACTOR * sum_i v_i``.

Qubit order (used everywhere in this project): variable ``q`` is qubit ``q``. Qubits
``0 .. n-1`` are the decisions ``x_0 .. x_{n-1}`` in the row order of the book, and qubits
``n .. n+m-1`` are the slack bits ``s_0 .. s_{m-1}``. Qiskit is little-endian, so in a
measured bitstring qubit 0 is the *rightmost* character; :func:`bitstring_to_bits` and
:func:`bits_to_bitstring` do that conversion, and basis state ``|k>`` has bit ``q`` equal to
``(k >> q) & 1``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from src import order_book

PENALTY_FACTOR = 1.1
N_SLACK_BITS = int(np.ceil(np.log2(order_book.CAPACITY_BLOCKS + 1)))
N_QUBITS = order_book.N_ORDERS_IN_BOOK + N_SLACK_BITS


@dataclass(frozen=True)
class Qubo:
    """A QUBO ``E(z) = offset + sum_q linear[q] z_q + sum_{p<q} quadratic[p, q] z_p z_q``.

    Attributes
    ----------
    linear : numpy.ndarray
        Coefficient of each binary variable, shape ``(n_qubits,)``, in cost units.
    quadratic : numpy.ndarray
        Strictly upper-triangular coupling matrix, shape ``(n_qubits, n_qubits)``.
    offset : float
        Constant term, ``lambda * C**2``.
    values : numpy.ndarray
        Value ``v_i`` of each order (cost units), shape ``(n_decision,)``.
    blocks : numpy.ndarray
        Overtime blocks ``b_i`` of each order (integers), shape ``(n_decision,)``.
    capacity : int
        Overtime capacity ``C`` in blocks.
    slack_weights : tuple of int
        Weights ``w_k`` of the slack bits.
    penalty : float
        Penalty weight ``lambda``.
    """

    linear: np.ndarray
    quadratic: np.ndarray
    offset: float
    values: np.ndarray
    blocks: np.ndarray
    capacity: int
    slack_weights: tuple[int, ...]
    penalty: float

    @property
    def n_decision(self) -> int:
        """Number of decision variables (orders in the book)."""
        return len(self.values)

    @property
    def n_qubits(self) -> int:
        """Number of binary variables, decisions plus slack bits."""
        return len(self.linear)


@dataclass(frozen=True)
class Ising:
    """Diagonal Ising Hamiltonian whose energy equals the QUBO energy.

    Attributes
    ----------
    operator : qiskit.quantum_info.SparsePauliOp
        ``sum_q h_q Z_q + sum_{p<q} J_pq Z_p Z_q`` on ``n_qubits`` qubits.
    offset : float
        Constant to add to ``<z|operator|z>`` to recover ``E(z)``.
    """

    operator: SparsePauliOp
    offset: float


def slack_weights(capacity: int) -> tuple[int, ...]:
    """Bounded binary encoding of an integer slack in ``0 .. capacity``.

    Powers of two ``1, 2, 4, ...`` are taken while their sum stays within the capacity, and a
    last weight makes up the remainder. Every integer from 0 to ``capacity`` is then reachable
    and nothing above it, so no slack setting can hide a violation.

    Parameters
    ----------
    capacity : int
        Largest slack value, in blocks. Must be a positive integer.

    Returns
    -------
    tuple of int
        Slack weights; ``(1, 2, 4, 1)`` for a capacity of 8.

    Raises
    ------
    ValueError
        If ``capacity`` is not a positive integer.
    """
    if int(capacity) != capacity or capacity < 1:
        raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
    weights: list[int] = []
    power = 1
    while sum(weights) + power <= capacity:
        weights.append(power)
        power *= 2
    remainder = int(capacity) - sum(weights)
    if remainder > 0:
        weights.append(remainder)
    return tuple(weights)


def build_qubo(values: Sequence[float], blocks: Sequence[int], capacity: int) -> Qubo:
    r"""Build the penalized QUBO of the overtime decision.

    The energy to minimize is

    .. math::

        E(x, s) = -\sum_i v_i x_i + \lambda \Big(\sum_q c_q z_q - C\Big)^2,
        \qquad \lambda = 1.1 \sum_i v_i,

    where ``z = (x, s)`` and ``c = (b, w)`` stacks the block counts and the slack weights.

    Parameters
    ----------
    values : sequence of float
        Value ``v_i >= 0`` of each order, in cost units.
    blocks : sequence of int
        Overtime blocks ``b_i`` of each order (integers, 2-hour blocks).
    capacity : int
        Overtime capacity ``C`` in blocks (positive integer).

    Returns
    -------
    Qubo
        Coefficients in the project's qubit order: decisions first, then slack bits.

    Raises
    ------
    ValueError
        If a value is negative, a block count is not an integer, the lengths differ, or the
        capacity is not a positive integer.

    Notes
    -----
    Why ``lambda = 1.1 * sum(v)`` is enough: with integer blocks and weights, any bitstring
    whose residual ``sum(c z) - C`` is not zero pays at least ``lambda * 1``. A bitstring with
    zero residual costs ``-v.x`` in ``[-sum(v), 0]``, so any non-zero residual costs at least
    ``-sum(v) + 1.1 sum(v) = 0.1 sum(v) > 0``. Every infeasible allocation, and every feasible
    allocation with the wrong slack, therefore sits strictly above every feasible allocation
    with its right slack. A larger factor would also separate them, but it flattens the
    objective relative to the penalty, which makes the landscape harder for QAOA.
    """
    v = np.asarray(values, dtype=float)
    b_raw = np.asarray(blocks, dtype=float)
    if v.shape != b_raw.shape:
        raise ValueError("values and blocks must have the same length")
    if np.any(v < 0):
        raise ValueError("values must be non-negative")
    if not np.all(np.equal(np.mod(b_raw, 1), 0)) or np.any(b_raw < 0):
        raise ValueError("blocks must be non-negative integers")
    weights = slack_weights(capacity)  # also validates the capacity
    b = b_raw.astype(int)
    penalty = PENALTY_FACTOR * float(v.sum())

    # Expand lambda (c.z - C)^2 using z_q^2 = z_q for binary variables:
    #   (c.z - C)^2 = sum_q c_q^2 z_q + 2 sum_{p<q} c_p c_q z_p z_q - 2 C sum_q c_q z_q + C^2
    # so each variable gets lambda (c_q^2 - 2 C c_q) on its linear term, each pair gets
    # 2 lambda c_p c_q, and lambda C^2 goes to the constant. The objective -v.x adds -v_i to
    # the linear term of the decision variables only (slack bits carry no value).
    c = np.concatenate([b, np.asarray(weights, dtype=int)]).astype(float)
    linear = penalty * (c**2 - 2.0 * capacity * c)
    linear[: len(v)] -= v
    quadratic = np.triu(2.0 * penalty * np.outer(c, c), k=1)
    offset = penalty * float(capacity) ** 2
    return Qubo(
        linear=linear,
        quadratic=quadratic,
        offset=offset,
        values=v,
        blocks=b,
        capacity=int(capacity),
        slack_weights=weights,
        penalty=penalty,
    )


def from_book(book: order_book.Book) -> Qubo:
    """Build the QUBO of a daily order book.

    Parameters
    ----------
    book : order_book.Book
        Today's book; its ``value`` and ``blocks`` columns and its capacity are used, in row
        order (row ``i`` is qubit ``i``).

    Returns
    -------
    Qubo
        The penalized QUBO of :func:`build_qubo`.
    """
    return build_qubo(book.orders["value"].to_numpy(), book.orders["blocks"].to_numpy(), book.capacity_blocks)


def qubo_energy(model: Qubo, bits: Sequence[int]) -> float:
    """Energy of one assignment of the binary variables.

    Parameters
    ----------
    model : Qubo
        The QUBO.
    bits : sequence of int
        Value of each variable in qubit order (``bits[q]`` is qubit ``q``).

    Returns
    -------
    float
        ``E(z)`` in cost units.
    """
    z = np.asarray(bits, dtype=float)
    return float(model.offset + model.linear @ z + z @ model.quadratic @ z)


def all_energies(model: Qubo) -> np.ndarray:
    """Energy of every basis state, indexed by the integer ``k`` of ``|k>``.

    Parameters
    ----------
    model : Qubo
        The QUBO.

    Returns
    -------
    numpy.ndarray
        Shape ``(2**n_qubits,)``; entry ``k`` is ``E(z)`` with ``z_q = (k >> q) & 1``.
    """
    n = model.n_qubits
    k = np.arange(2**n)
    z = ((k[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    return model.offset + z @ model.linear + np.einsum("kp,pq,kq->k", z, model.quadratic, z)


def to_ising(model: Qubo) -> Ising:
    """Convert the QUBO to a diagonal Ising Hamiltonian built directly as a SparsePauliOp.

    The change of variable is ``z_q = (1 - Z_q) / 2``, where ``Z_q`` is the Pauli-Z
    eigenvalue: ``|0>`` gives ``Z = +1`` and ``z = 0``, ``|1>`` gives ``Z = -1`` and ``z = 1``,
    so a measured bit 1 means "variable equals 1". Substituting,

    - ``a_q z_q = a_q/2 - (a_q/2) Z_q``
    - ``Q_pq z_p z_q = (Q_pq/4) (1 - Z_p - Z_q + Z_p Z_q)``

    which gives ``h_q = -a_q/2 - sum_{p != q} Q_pq/4``, ``J_pq = Q_pq/4`` and a constant
    ``offset + sum_q a_q/2 + sum_{p<q} Q_pq/4``.

    Parameters
    ----------
    model : Qubo
        The QUBO.

    Returns
    -------
    Ising
        Operator on ``n_qubits`` qubits (qubit ``q`` is variable ``q``) and its constant.
    """
    n = model.n_qubits
    a, coupling = model.linear, model.quadratic
    symmetric = coupling + coupling.T  # every pair once in each direction, diagonal zero
    h = -a / 2.0 - symmetric.sum(axis=1) / 4.0
    terms: list[tuple[str, list[int], float]] = [("Z", [q], float(h[q])) for q in range(n) if h[q] != 0.0]
    rows, cols = np.nonzero(coupling)
    terms += [("ZZ", [int(p), int(q)], float(coupling[p, q] / 4.0)) for p, q in zip(rows, cols, strict=True)]
    constant = model.offset + float(a.sum()) / 2.0 + float(coupling.sum()) / 4.0
    # from_sparse_list places each coefficient on the listed qubit indices, so the label order
    # (rightmost character = qubit 0) is handled by Qiskit and cannot be reversed by mistake.
    return Ising(operator=SparsePauliOp.from_sparse_list(terms, num_qubits=n).simplify(), offset=constant)


def bitstring_to_bits(bitstring: str) -> tuple[int, ...]:
    """Convert a Qiskit bitstring (qubit 0 rightmost) to bits in qubit order.

    Parameters
    ----------
    bitstring : str
        Measurement outcome as Qiskit prints it, for example ``"00000000101"``.

    Returns
    -------
    tuple of int
        ``bits[q]`` is the value of qubit ``q``.
    """
    return tuple(int(ch) for ch in reversed(bitstring))


def bits_to_bitstring(bits: Sequence[int]) -> str:
    """Convert bits in qubit order to a Qiskit bitstring (qubit 0 rightmost).

    Parameters
    ----------
    bits : sequence of int
        ``bits[q]`` is the value of qubit ``q``.

    Returns
    -------
    str
        The bitstring Qiskit would report for that basis state.
    """
    return "".join(str(int(b)) for b in reversed(list(bits)))


def decision_from_index(model: Qubo, index: int) -> tuple[int, ...]:
    """Decision bits ``x_0 .. x_{n-1}`` of basis state ``|index>``.

    Parameters
    ----------
    model : Qubo
        The QUBO (gives the number of decision variables).
    index : int
        Integer label ``k`` of the basis state.

    Returns
    -------
    tuple of int
        One bit per order, in book row order.
    """
    return tuple((int(index) >> q) & 1 for q in range(model.n_decision))
