"""
conftest.py
===========

AI use: written with Claude (Anthropic) as a coding assistant; reviewed, run and understood by the author
(declaration in docs/AI_USE.md and in the appendix of the paper).

Safety net for `python -m pytest tests`: before every test the project is pointed at an empty temporary folder, so a test
can never write fake data into the real data/ or results/ folders. (The tests also do this themselves; this is the
second lock.)
"""

import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(autouse=True)
def _never_touch_the_real_project_folders():
    from test_pipeline import use_workdir
    use_workdir(tempfile.mkdtemp(prefix="ada_pytest_"))
    yield
