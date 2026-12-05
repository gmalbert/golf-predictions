"""Read-only documentation validation plus focused checks of original code sketches.

Does not import Streamlit/train models/contact providers/change existing app files.
Scratch files are created only under this report directory and removed afterward.
Requires numpy and pandas; UI/ML framework integrations remain unexecuted.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sqlite3
import tempfile
import tomllib
from contextlib import closing

import numpy as np
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parent
RESULTS: list[str] = []


def namespace(proposal_id: str) -> dict:
    paths = {"F": "02_FEATURE_ENHANCEMENTS.md", "D": "03_DESIGN_ENHANCEMENTS.md",
             "B": "04_BACKEND_ENHANCEMENTS.md", "M": "05_MODEL_ENHANCEMENTS.md"}
    content = (BASE / paths[proposal_id[0]]).read_text(encoding="utf-8")
    section = re.search(rf"^## {proposal_id} — .*?(?=^## |\Z)", content, re.M | re.S)
    if section is None:
        raise AssertionError(proposal_id)
    blocks = re.findall(r"```python\n(.*?)\n```", section.group(), re.S)
    scope = {"__name__": "assessment_example"}
    for code in blocks:
        exec(compile(code, proposal_id, "exec"), scope)
    return scope


def checked(name: str) -> None:
    RESULTS.append(name)


def validate_structure() -> None:
    total, python_blocks = 0, 0
    for filename in ["02_FEATURE_ENHANCEMENTS.md", "03_DESIGN_ENHANCEMENTS.md",
                     "04_BACKEND_ENHANCEMENTS.md", "05_MODEL_ENHANCEMENTS.md"]:
        content = (BASE / filename).read_text(encoding="utf-8")
        sections = re.findall(r"^## ([FDBM]\d{2}) — (.*?)(?=^## |\Z)", content,
                              re.M | re.S)
        assert len(sections) == 16, filename
        for identity, section in sections:
            assert "**Priority: P" in section and "Effort:" in section, identity
            assert "**Acceptance:" in section, identity
            assert re.search(r"```\w+\n", section), identity
        total += len(sections)
        for language, code in re.findall(r"```(\w+)\n(.*?)\n```", content, re.S):
            if language == "python":
                ast.parse(code)
                python_blocks += 1
            elif language == "toml":
                tomllib.loads(code)
    checked(f"64 proposals, metadata/acceptance/code present; {python_blocks} Python blocks parse; TOML parses")
    for path in BASE.glob("*.md"):
        content = path.read_text(encoding="utf-8")
        assert content.count("```") % 2 == 0, path.name
        prose = re.sub(r"```.*?```", "", content, flags=re.S)
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", prose):
            if "://" in target:
                continue
            filename, _, anchor = target.partition("#")
            destination = path.parent / filename if filename else path
            assert destination.exists(), (path.name, target)
            if anchor and destination.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", destination.read_text(encoding="utf-8"), re.M)
                anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
                assert anchor in anchors, (path.name, target)
    checked("All local Markdown links/anchors resolve and code fences balance")


def validate_examples() -> None:
    scope = namespace("F02")
    assert np.isclose(scope["price_card"](.02, 101)["ev_per_unit"], 1.02)
    assert scope["place_decimal"](11, .25) == 3.5
    checked("F02 exact-price EV and fractional-place decimal conversion")

    records = pd.DataFrame({"status": ["settled", "settled", "pending"],
                            "settled_at": ["2026-01-01", "2026-01-02", None],
                            "pick_id": ["a", "b", "c"], "pnl": [-1, -1, None],
                            "stake": [1, 1, 10]})
    result = namespace("F03")["journal_summary"](records)
    assert result["max_drawdown"] == -2 and result["roi"] == -1
    assert result["pending"] == 1
    checked("F03 initial-loss drawdown and pending-bet exclusion")

    conditional = namespace("F06")["conditional_withdrawal"]
    p = conditional(pd.Series([.6, .4], index=["a", "b"]), ["a"])
    assert np.allclose(p, [0, 1])
    try:
        conditional(pd.Series([.6, .4], index=["a", "b"]), ["a", "b"])
        raise AssertionError("All-withdrawn field accepted")
    except ValueError:
        pass
    checked("F06 withdrawal remains zero and all-inactive field rejected")

    objective, picks = namespace("F09")["plan_small_season"]([[10, 8], [9, 1]])
    assert objective == 17 and picks == (1, 0)
    checked("F09 season allocation improves on greedy choice without reusing golfers")

    matchup = namespace("F11")["matchup_from_draws"]([70, 72, 71], [71, 71, 71])
    assert np.isclose(sum(matchup[k] for k in ("win", "tie", "loss")), 1)
    assert matchup["conditional_win_if_no_tie"] == .5
    checked("F11 matchup tie/loss/win partition")

    assert "Unavailable" in namespace("D10")["decision_label"](False, .1)
    query = namespace("D13")["research_query"]("abc", "run", ["a&b"])
    assert "%26" in query
    checked("D10 unavailable evidence and D13 URL encoding")

    decimal = namespace("B08")["proportional_novig"]
    assert np.isclose(decimal([2, 3], True)["probabilities"].sum(), 1)
    try:
        decimal([2, 3], False)
        raise AssertionError("Incomplete market normalized")
    except ValueError:
        pass
    checked("B08 complete-book normalization and incomplete-market rejection")

    with tempfile.TemporaryDirectory(prefix="verification-", dir=BASE) as scratch:
        directory = pathlib.Path(scratch)
        namespace("B04")["publish_pointer"](directory, {"run_id": "a"})
        namespace("B04")["publish_pointer"](directory, {"run_id": "b"})
        assert json.loads((directory / "latest.json").read_text())["run_id"] == "b"
        assert not list(directory.glob("*.tmp"))
        checked("B04 published pointer replacement and scratch cleanup")

        database = directory / "ledger.db"
        connection = sqlite3.connect(database)
        for proposal in ("B02", "B05"):
            text = (BASE / "04_BACKEND_ENHANCEMENTS.md").read_text(encoding="utf-8")
            section = re.search(rf"^## {proposal} — .*?(?=^## |\Z)", text, re.M | re.S).group()
            for sql in re.findall(r"```sql\n(.*?)\n```", section, re.S):
                connection.executescript(sql)
        connection.execute("INSERT INTO paper_picks VALUES (?,?,?,?,?,?,?,?)",
                           ("pick", "event", "player", "run", 21, 1, "2026-01-01", "v1"))
        connection.commit(); connection.close()
        namespace("B16")["backup_ledger"](database, directory / "backup.db")
        with closing(sqlite3.connect(directory / "backup.db")) as restored:
            assert restored.execute("SELECT COUNT(*) FROM paper_picks").fetchone()[0] == 1
            assert restored.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        checked("B02/B05 schemas execute and B16 backup restores a decision record")

    softmax = namespace("M04")["field_softmax"]
    assert np.allclose(softmax([1, 2, 3], 1), softmax([101, 102, 103], 1))
    assert np.isclose(softmax([1, 2, 3], 1).sum(), 1)
    checked("M04 field-softmax sum and constant-shift invariance")

    distribution = namespace("M06")["completed_finish_probabilities"]([[70, 70, 71], [72, 71, 73]])
    assert np.isclose(distribution["win"].sum(), 1)
    assert np.all(distribution["win"] <= distribution["top5"])
    checked("M06 tied-leader win shares and nested finish probabilities")

    live = namespace("M10")["update_live_skill"](0, 1, 2, 1)
    assert live == {"mean": 1, "variance": .5}
    updated = namespace("M14")["state_update"](0, 1, 10, .1, 2, 1)
    assert np.isclose(updated[0], 4 / 3)
    checked("M10/M14 evidence update and increased uncertainty after time away")

    crps = namespace("M15")["crps_sorted"]
    samples = np.array([1., 2., 3., 7.])
    pairwise = np.abs(samples - 2).mean() - .5 * np.abs(samples[:, None] - samples).mean()
    assert np.isclose(crps(samples, 2), pairwise)
    assert np.isclose(crps([3], 2), 1)
    checked("M15 sorted CRPS equals pairwise definition, including singleton")

    better = namespace("M16")["paired_improvement"]([2, 3, 4], [1, 2, 3], repetitions=100)
    assert better["supports_improvement"] and better["interval"] == [1., 1.]
    checked("M16 aligned paired improvement interval")


if __name__ == "__main__":
    validate_structure()
    validate_examples()
    print(json.dumps({"status": "passed", "checks": RESULTS,
                      "limits": "UI, third-party ML integrations, YAML/Docker and deployment not executed"}, indent=2))
