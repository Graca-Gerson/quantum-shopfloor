"""Tests for scripts/run_notebooks.py: which notebooks run, where they run, and what is saved.

The execution tests start a real Python kernel on a tiny temporary notebook (a few seconds),
so the runner is checked as it is used, without executing the project notebooks themselves.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError


def _notebook(path: Path, *sources: str) -> Path:
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(src) for src in sources]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.write(nb, path)
    return path


@pytest.fixture
def folder(run_notebooks, tmp_path, monkeypatch):
    monkeypatch.setattr(run_notebooks, "NOTEBOOKS", tmp_path)
    for name in ("01_data.ipynb", "02_quantum.ipynb", "02b_extra.ipynb"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "notes.md").write_text("not a notebook", encoding="utf-8")
    return tmp_path


def test_without_arguments_every_notebook_runs_in_name_order(run_notebooks, folder, monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(run_notebooks, "run", lambda path: ran.append(path.name))
    assert run_notebooks.main([]) == 0
    assert ran == ["01_data.ipynb", "02_quantum.ipynb", "02b_extra.ipynb"]


def test_a_prefix_selects_only_the_matching_notebooks(run_notebooks, folder, monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(run_notebooks, "run", lambda path: ran.append(path.name))
    assert run_notebooks.main(["02"]) == 0
    assert ran == ["02_quantum.ipynb", "02b_extra.ipynb"]
    ran.clear()
    assert run_notebooks.main(["01", "02b"]) == 0
    assert ran == ["01_data.ipynb", "02b_extra.ipynb"]


def test_a_prefix_that_matches_nothing_is_reported(run_notebooks, folder, monkeypatch, capsys) -> None:
    monkeypatch.setattr(run_notebooks, "run", lambda path: pytest.fail("nothing should run"))
    assert run_notebooks.main(["03"]) == 1
    assert "no notebook matches 03" in capsys.readouterr().err


def test_run_executes_from_the_notebook_folder_and_saves_the_outputs(run_notebooks, tmp_path, capsys) -> None:
    path = _notebook(tmp_path / "tiny.ipynb", "import os\nprint(os.getcwd())", "6 * 7")
    run_notebooks.run(path)
    saved = nbformat.read(path, as_version=4)
    printed = saved.cells[0].outputs[0]["text"].strip()
    assert Path(printed).resolve() == tmp_path.resolve()  # relative paths in a notebook start at its folder
    assert saved.cells[1].outputs[0]["data"]["text/plain"] == "42"
    assert "executed tiny.ipynb" in capsys.readouterr().out


def test_a_failing_notebook_is_not_overwritten(run_notebooks, tmp_path) -> None:
    path = _notebook(tmp_path / "broken.ipynb", "print('before')", "raise RuntimeError('cell failed')")
    before = path.read_bytes()
    with pytest.raises(CellExecutionError, match="cell failed"):
        run_notebooks.run(path)
    assert path.read_bytes() == before  # the saved outputs of the last good run are kept
