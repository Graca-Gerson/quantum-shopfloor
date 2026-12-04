"""Allowed key paths of the real-run files: anything outside the list is a test failure.

A key path joins the keys from the root with ``/``; a list position is written ``[]``, a measured
bitstring (a key of ``counts``) ``<bitstring>``. Backend names and mitigation settings are kept
literally, so an unknown one shows up as a path outside the list.
"""

from __future__ import annotations

import re

BACKENDS = ("ibm_kingston", "ibm_fez", "ibm_marrakesh")
SETTINGS = ("none", "dd_twirling")
_CANDIDATE = ("backend_name", "median_cz_error", "median_readout_error", "n_couplers", "num_qubits")
_CIRCUIT = ("depth", "two_qubit_gates", "initial_layout")
_BOOK = (
    "best_sample_ratio",
    "decision",
    "decision_is_optimum",
    "decision_ratio",
    "decision_value",
    "fraction_of_ideal",
    "ideal_p_optimum",
    "index",
    "p_feasible",
    "p_optimum",
)

JOB_RECORD = (
    {"backend", "book_indices", "estimated_quantum_seconds", "mode", "p", "shots", "submitted_utc"}
    | {f"jobs/{s}" for s in SETTINGS}
    | {f"circuits/[]/{k}" for k in ("index", *_CIRCUIT)}
    | {f"backend_candidates/{b}/{k}" for b in BACKENDS for k in _CANDIDATE}
)

REPORT = (
    {
        "backend",
        "date_utc",
        "estimated_quantum_seconds",
        "mitigation_applied",
        "mitigation_note",
        "mode",
        "objective",
        "p",
        "shots",
        "submitted_utc",
        "verdict",
        "verdict_rule",
    }
    | {f"mitigation_settings/{s}/{k}" for s in SETTINGS for k in ("dynamical_decoupling", "twirling")}
    | {f"backend_candidates/{b}/{k}" for b in BACKENDS for k in _CANDIDATE}
    | {f"runs/[]/{k}" for k in ("job_id", "median_p_optimum", "setting", "verdict")}
    | {f"runs/[]/books/[]/{k}" for k in _BOOK}
    | {f"runs/[]/books/[]/circuit/{k}" for k in _CIRCUIT}
    | {"runs/[]/books/[]/counts/<bitstring>"}
)

_BITSTRING = re.compile(r"[01]+")


def key_paths(node, prefix: str = "") -> set[str]:
    """Every key path of a JSON value, down to its leaves (see the module docstring)."""
    if isinstance(node, dict):
        paths = set()
        for key, value in node.items():
            name = "<bitstring>" if prefix.endswith("counts") and _BITSTRING.fullmatch(key) else key
            paths |= key_paths(value, f"{prefix}/{name}" if prefix else name)
        return paths
    if isinstance(node, list) and any(isinstance(v, (dict, list)) for v in node):
        return set().union(*(key_paths(v, f"{prefix}/[]") for v in node))
    return {prefix}


def unexpected(node, allowed: set[str]) -> set[str]:
    """Key paths of ``node`` that are not in ``allowed``."""
    return key_paths(node) - allowed
