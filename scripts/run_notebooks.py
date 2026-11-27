"""Execute the project notebooks in place, with the project's own Python kernel.

Run from the repository root (inside the project's virtual environment)::

    python scripts/run_notebooks.py            # every notebook in notebooks/
    python scripts/run_notebooks.py 02         # only notebooks whose name starts with "02"

Each notebook runs from the ``notebooks/`` folder with the ``python3`` kernel, which in the
project's virtual environment is that environment's own interpreter. Outputs are saved into
the notebook, so they can be read on GitHub without running anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
TIMEOUT_SECONDS = 1800  # generous on purpose: notebook 02 evaluates a p = 1 energy grid and transpiles a circuit


def run(path: Path) -> None:
    """Execute one notebook and save it with its outputs.

    Parameters
    ----------
    path : pathlib.Path
        Notebook to execute.
    """
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, timeout=TIMEOUT_SECONDS, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS)}}
    )
    client.execute()
    nbformat.write(notebook, path)
    print(f"executed {path.relative_to(ROOT)}")


def main(argv: list[str]) -> int:
    """Execute the selected notebooks.

    Parameters
    ----------
    argv : list of str
        Optional name prefixes.

    Returns
    -------
    int
        Exit status.
    """
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    if argv:
        paths = [p for p in paths if any(p.name.startswith(prefix) for prefix in argv)]
    for path in paths:
        run(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
