"""Docs index contract (M5.2 ticket H): every registered report and entry is real.

``docs/STATUS.md`` must let a reader tell apart three things: what main can run,
what only the server has reported, and what input is still missing. That is only
true if the paths in the index exist, so this module checks the table instead of
trusting it.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATUS = REPO / "docs" / "STATUS.md"
README = REPO / "README.md"

#: Reports produced on the training server that the index has to name.
SERVER_REPORTS = (
    "M5_1_WEEK7_REAL_RESULTS_2026-11-30.md",
    "M6_ROLE_EXPERIMENT_2026-11-30.md",
    "M6_COLLECTRI_DIRECT_EDGE_2026-12-02.md",
    "M6_COLLECTRI_TWO_HOP_2026-12-02.md",
    "M6_ABC_MULTIVIEW_RESULTS_2026-12-03.md",
)

#: Entry points that only exist on the training server; main must say so instead of faking them.
SERVER_ONLY_SCRIPTS = ("collectri_probe.py",)

#: A main entry point that now exists and must be listed (ticket: M6 downstream).
DOWNSTREAM_ENTRY = "scripts/run_downstream_de.py"


def _status_text() -> str:
    return STATUS.read_text(encoding="utf-8")


def _index_section() -> str:
    text = _status_text()
    assert "## 任务索引" in text, "STATUS.md must open with the task index"
    return text.split("## 任务索引", 1)[1].split("\n## ", 1)[0]


def _expand_braces(path: str) -> list[str]:
    match = re.match(r"^(.*)\{([^}]*)\}(.*)$", path)
    if match is None:
        return [path]
    prefix, group, suffix = match.groups()
    return [prefix + item.strip() + suffix for item in group.split(",")]


def test_the_index_registers_every_server_report():
    section = _index_section()
    for name in SERVER_REPORTS:
        assert name in section, f"{name} is missing from the STATUS index"
        assert (REPO / "docs" / name).exists(), f"{name} does not exist in docs/"


def test_every_local_link_in_the_index_resolves():
    section = _index_section()
    targets = re.findall(r"\]\(([^)]+)\)", section)
    assert targets, "the index must link its reports"
    missing = [target for target in targets
               if "://" not in target and not (STATUS.parent / target).exists()]
    assert missing == [], f"broken links in the STATUS index: {missing}"


def test_every_repo_path_in_the_index_exists():
    section = _index_section()
    rows = [line for line in section.splitlines() if line.strip().startswith("|")]
    checked = 0
    missing = []
    for row in rows:
        if "不在 main" in row or "缺失" in row:
            continue        # the row is *claiming* that path does not exist here
        for candidate in re.findall(r"(?:scripts|src|configs)/[\w{},./-]+", row):
            for expanded in _expand_braces(candidate.rstrip(".,;")):
                checked += 1
                if not (REPO / expanded).exists():
                    missing.append(expanded)
    assert checked >= 5, "the index must name the main entry points"
    assert missing == [], f"index names paths that do not exist: {sorted(set(missing))}"


def test_server_only_entries_are_marked_and_really_absent():
    section = _index_section()
    assert "不在 main" in section          # the marker the index promises
    for script in SERVER_ONLY_SCRIPTS:
        assert not (REPO / script).exists(), \
            f"{script} exists now; update the index marker instead of leaving it stale"
        assert script in section or script.split("/")[-1] in section


def test_the_downstream_entry_exists_and_is_not_confused_with_the_server_one():
    """The M6 entry point now exists in main, and the index says whose code it is."""
    section = _index_section()
    assert (REPO / DOWNSTREAM_ENTRY).exists()
    assert DOWNSTREAM_ENTRY in section
    assert "不等同服务器实现" in section or "未入库" in section
    # the module behind the entry point must be importable without torch
    import subprocess
    import sys
    code = ("import cofi_gene.downstream as d; "
            "print(sorted(d.__all__)[:3])")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "DEFAULT_MLP" in result.stdout


def test_readme_points_at_the_index():
    readme = README.read_text(encoding="utf-8")
    assert "docs/STATUS.md" in readme
    assert "任务索引" in readme


def test_the_status_page_states_the_current_verification_boundary():
    text = _status_text()
    assert "426 passed" in text
    assert "CUDA" in text                   # the CPU-only boundary is spelled out
