"""Tests of attentionvis/README.md: the files, commands and constants it names are the ones in the repository."""

from __future__ import annotations

import re
from pathlib import Path

from attentionvis import figure

REPOSITORY = Path(__file__).resolve().parents[2]
PACKAGE = REPOSITORY / "src" / "attentionvis"
README = (PACKAGE / "README.md").read_text()


def section(title: str) -> str:
    start = README.index(title)
    end = README.find("\n## ", start + len(title))
    return README[start:end if end != -1 else None]


def test_files_table_lists_every_module():
    listed = re.findall(r"^\| `(\w+\.py)` \|", section("## Files"), flags=re.MULTILINE)
    assert listed == ["patterns.py", "labels.py", "figure.py"]
    assert sorted(listed) == sorted(path.name for path in PACKAGE.glob("*.py") if path.name != "__init__.py")


def test_commands_name_existing_paths():
    commands = section("## Commands")
    assert "uv run python experiments/exp2anchortokenhead/run_fig7_attention.py" in commands
    assert "uv run pytest tests/attentionvis src/attentionvis" in commands
    for path in ("experiments/exp2anchortokenhead/run_fig7_attention.py", "tests/attentionvis/test_figure.py",
                 "tests/attentionvis/test_patterns.py"):
        assert path in README and (REPOSITORY / path).is_file()
    assert "`experiments/exp2anchortokenhead/` (`config.FIG7_PANELS`, `run_fig7_attention.py`)" in README
    for name in ("config.py", "anchors.py", "anchor_attention.py"):
        assert (REPOSITORY / "experiments" / "exp2anchortokenhead" / name).is_file()


def test_constants_quoted_in_the_text():
    assert f"`MIN_ATTENTION` ({figure.MIN_ATTENTION})" in README
    assert f"`MAX_LINE_WIDTH` ({figure.MAX_LINE_WIDTH:g} pt)" in README

