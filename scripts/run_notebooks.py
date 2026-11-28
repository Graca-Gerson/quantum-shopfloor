"""Execute the project notebooks in place, with the project's own Python kernel.

Run from the repository root (inside the project's virtual environment)::

    python scripts/run_notebooks.py            # every notebook in notebooks/
    python scripts/run_notebooks.py 02         # only notebooks whose name starts with "02"

Each notebook runs from its own folder with the ``python3`` kernel, which in the project's
virtual environment is that environment's own interpreter. Outputs are saved into the notebook,
so they can be read on GitHub without running anything; a notebook whose cell fails is left as
it was, with the outputs of its last good run.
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

    Raises
    ------
    nbclient.exceptions.CellExecutionError
        If a cell fails; the file on disk is then left unchanged.
    """
    notebook = nbformat.read(path, as_version=4)
    # The kernel starts in the notebook's own folder, so relative paths inside it ("../results")
    # mean the same thing here as when the notebook is opened in Jupyter.
    client = NotebookClient(
        notebook, timeout=TIMEOUT_SECONDS, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
    )
    client.execute()  # raises before the write below, so a failed run never overwrites the file
    nbformat.write(notebook, path)
    print(f"executed {path.name}")


def main(argv: list[str]) -> int:
    """Execute the selected notebooks.

    Parameters
    ----------
    argv : list of str
        Optional name prefixes.

    Returns
    -------
    int
        Exit status: 0 when the selected notebooks ran, 1 when a prefix selects nothing (a typo
        would otherwise look like a successful run).
    """
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    if argv:
        paths = [p for p in paths if any(p.name.startswith(prefix) for prefix in argv)]
    if not paths:
        print(f"no notebook matches {' '.join(argv)} in {NOTEBOOKS.name}/", file=sys.stderr)
        return 1
    for path in paths:
        run(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
