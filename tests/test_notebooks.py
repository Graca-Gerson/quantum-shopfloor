"""The notebooks open on Colab from a README button and on a local clone, with no local path."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
REPO_URL = "https://github.com/Graca-Gerson/quantum-shopfloor"
COLAB = "https://colab.research.google.com/github/Graca-Gerson/quantum-shopfloor/blob/main/notebooks/"


def _colab_cell(nb) -> tuple[int, str]:
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and "google.colab" in cell.source:
            return i, cell.source
    raise AssertionError("no Colab setup cell")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_colab_setup_comes_before_the_project_is_imported(path):
    nb = nbformat.read(path, as_version=4)
    index, source = _colab_cell(nb)
    first_import = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "from src import" in c.source)
    assert index < first_import
    assert nb.cells[index - 1].cell_type == "markdown" and "Colab" in nb.cells[index - 1].source
    assert f"{REPO_URL}.git" in source and "requirements.txt" in source


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_colab_setup_does_nothing_outside_colab(path, monkeypatch, tmp_path):
    _, source = _colab_cell(nbformat.read(path, as_version=4))

    def refuse(*args, **kwargs):
        raise AssertionError("the Colab cell ran a command outside Colab")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.chdir(tmp_path)
    exec(compile(source, path.name, "exec"), {})
    assert Path.cwd() == tmp_path and os.listdir(tmp_path) == []


@pytest.mark.parametrize("readme", ["README.md", "README.en.md"])
def test_every_notebook_has_a_colab_button_in_each_readme(readme):
    text = (ROOT / readme).read_text(encoding="utf-8")
    linked = set(re.findall(re.escape(COLAB) + r"([\w.]+\.ipynb)", text))
    assert linked == {p.name for p in NOTEBOOKS}
