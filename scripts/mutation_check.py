"""Mutation check of the QUBO/Ising formulation (quality gate G5).

Each mutation is a deliberate, plausible bug in ``src/qubo.py`` (wrong penalty sign, wrong
penalty weight, a missing slack bit, a wrong coefficient, reversed qubit order, a wrong Ising
sign, ...). For each one, the script copies the package and the formulation tests to a
temporary folder, applies the mutation there, and runs the tests. A mutation is *killed* when
at least one test fails. The repository itself is never modified.

Run from the repository root::

    python scripts/mutation_check.py

The result goes to ``results/mutation_check.json``. The script exits with status 1 if any
mutation survives (a surviving mutation means a missing test).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = "src/qubo.py"
TESTS = "tests/test_qubo.py"
RESULTS_PATH = ROOT / "results" / "mutation_check.json"


@dataclass(frozen=True)
class Mutation:
    """One deliberate change to the formulation source.

    Attributes
    ----------
    key : str
        Short identifier, for example ``"M01"``.
    description : str
        What the bug would mean for the model.
    old : str
        Exact text in ``src/qubo.py``; it must occur exactly once.
    new : str
        Replacement text.
    """

    key: str
    description: str
    old: str
    new: str


MUTATIONS = [
    Mutation(
        "M01",
        "penalty sign flipped (violations rewarded)",
        "penalty = PENALTY_FACTOR * float(v.sum())",
        "penalty = -PENALTY_FACTOR * float(v.sum())",
    ),
    Mutation(
        "M02", "penalty weight too small (lambda = 0.5 x sum of values)", "PENALTY_FACTOR = 1.1", "PENALTY_FACTOR = 0.5"
    ),
    Mutation(
        "M03",
        "penalty weight at the edge (lambda = 1.0 x sum of values)",
        "PENALTY_FACTOR = 1.1",
        "PENALTY_FACTOR = 1.0",
    ),
    Mutation(
        "M04",
        "last slack bit missing (slack covers only 0..7)",
        "    if remainder > 0:\n        weights.append(remainder)",
        "    pass",
    ),
    Mutation(
        "M05",
        "linear coefficient of the penalty expansion wrong (-C c instead of -2 C c)",
        "c**2 - 2.0 * capacity * c",
        "c**2 - capacity * c",
    ),
    Mutation("M06", "objective sign flipped (value minimized)", "linear[: len(v)] -= v", "linear[: len(v)] += v"),
    Mutation(
        "M07", "quadratic term missing the factor 2", "2.0 * penalty * np.outer(c, c)", "penalty * np.outer(c, c)"
    ),
    Mutation(
        "M08",
        "quadratic matrix keeps the diagonal (c_q^2 counted twice)",
        "np.outer(c, c), k=1)",
        "np.outer(c, c), k=0)",
    ),
    Mutation(
        "M09", "capacity off by one in the penalty", "c**2 - 2.0 * capacity * c", "c**2 - 2.0 * (capacity - 1) * c"
    ),
    Mutation("M10", "constant term of the QUBO dropped", "offset = penalty * float(capacity) ** 2", "offset = 0.0"),
    Mutation(
        "M11",
        "qubit order reversed when decoding a basis state",
        "(int(index) >> q) & 1",
        "(int(index) >> (model.n_qubits - 1 - q)) & 1",
    ),
    Mutation(
        "M12",
        "qubit order reversed when reading a Qiskit bitstring",
        "int(ch) for ch in reversed(bitstring)",
        "int(ch) for ch in bitstring",
    ),
    Mutation(
        "M13",
        "Ising field sign flipped (z = (1 + Z)/2 used for the linear part)",
        "h = -a / 2.0 - symmetric.sum(axis=1) / 4.0",
        "h = a / 2.0 - symmetric.sum(axis=1) / 4.0",
    ),
    Mutation(
        "M14",
        "Ising field missing the coupling contribution sign",
        "h = -a / 2.0 - symmetric.sum(axis=1) / 4.0",
        "h = -a / 2.0 + symmetric.sum(axis=1) / 4.0",
    ),
    Mutation(
        "M15",
        "Ising coupling with the wrong factor (Q/2 instead of Q/4)",
        "float(coupling[p, q] / 4.0)",
        "float(coupling[p, q] / 2.0)",
    ),
    Mutation("M16", "Ising constant missing the coupling part", " + float(coupling.sum()) / 4.0", ""),
    Mutation("M17", "negative values accepted", "if np.any(v < 0):", "if np.any(v < -1):"),
]


def _run_tests(workdir: Path) -> tuple[bool, list[str]]:
    """Run the formulation tests in ``workdir`` and return (passed, failing test names)."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", TESTS, "-q", "-rf", "-p", "no:cacheprovider"],
        cwd=workdir,
        capture_output=True,
        text=True,
        check=False,
    )
    failing = sorted(set(re.findall(r"^FAILED [^:]+::([A-Za-z0-9_]+)", proc.stdout, re.M)))
    errors = re.findall(r"^ERROR ", proc.stdout, re.M)
    return proc.returncode == 0, failing + (["<collection error>"] if errors and not failing else [])


def _workspace(tmp: Path) -> Path:
    """Copy the package, the formulation tests and the pytest configuration to ``tmp``."""
    shutil.copytree(ROOT / "src", tmp / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp / "tests").mkdir()
    shutil.copy2(ROOT / TESTS, tmp / TESTS)
    shutil.copy2(ROOT / "pyproject.toml", tmp / "pyproject.toml")
    return tmp


def main() -> int:
    """Run the baseline and every mutation; write the JSON report.

    Returns
    -------
    int
        Process exit status: 0 if every mutation is killed, 1 otherwise.

    Raises
    ------
    RuntimeError
        If the unmutated tests fail, or a mutation's text does not occur exactly once.
    """
    source = (ROOT / TARGET).read_text(encoding="utf-8")
    report: dict = {"target": TARGET, "tests": TESTS, "mutations": []}
    with tempfile.TemporaryDirectory() as tmp_name:
        work = _workspace(Path(tmp_name))
        passed, failing = _run_tests(work)
        if not passed:
            raise RuntimeError(f"baseline tests fail before any mutation: {failing}")
        for m in MUTATIONS:
            if source.count(m.old) != 1:
                raise RuntimeError(f"{m.key}: text to mutate occurs {source.count(m.old)} times")
            (work / TARGET).write_text(source.replace(m.old, m.new), encoding="utf-8")
            passed, failing = _run_tests(work)
            report["mutations"].append(
                {"key": m.key, "description": m.description, "killed": not passed, "failing_tests": failing}
            )
            print(f"{m.key} {'killed' if not passed else 'SURVIVED'} ({len(failing)} failing) {m.description}")
        (work / TARGET).write_text(source, encoding="utf-8")
    killed = sum(r["killed"] for r in report["mutations"])
    report["summary"] = {"n_mutations": len(MUTATIONS), "killed": killed, "survived": len(MUTATIONS) - killed}
    RESULTS_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"{killed}/{len(MUTATIONS)} mutations killed")
    return 0 if killed == len(MUTATIONS) else 1


if __name__ == "__main__":
    sys.exit(main())
