"""Regression checks for navigation mistakes that still point to tracked files."""

from datetime import date

from scripts import check_docs


def test_schema_and_command_paths():
    docs = dict.fromkeys(check_docs.ENTRY_POINTS, "Schema 15")
    files = {"scripts/schema15_live_supervisor.py", "docs/archive/report.md"}
    docs["docs/windows-workstation.md"] += " [supervisor](../scripts/schema15_live_supervisor.py)"
    docs["docs/README.md"] += "\n```powershell\ngit grep word -- docs/archive/report.md\n```"
    assert not list(check_docs.navigation_errors(docs, files))

    docs["scripts/README.md"] += "\n## Active Schema 14"
    docs["docs/README.md"] += "\n```powershell\ngit grep word -- docs/report.md\n```"
    docs["docs/windows-workstation.md"] += "\n```powershell\npy ppo_long.py\n```"
    docs["docs/README.md"] += "\nTry `py scripts/retired.py`"
    errors = list(check_docs.navigation_errors(docs, files))
    assert any("missing scripts/retired.py" in error for error in errors)
    assert any("retired PPO" in error for error in errors)
    assert any("Schema 14" in error for error in errors)
    assert any("missing docs/report.md" in error for error in errors)


def test_heading_anchors_ignore_examples():
    source = """## [Run](guide.md) settings
<a id="legacy"></a>
```powershell
# Unrelated example
```
"""
    assert check_docs.anchors(source) == {"run-settings", "legacy"}


def test_overdue_entries_warn_without_reclassifying():
    rows = [
        {"id": "OLD-01", "status": "pilot", "updated": "2026-12-01"},
        {"id": "OLD-02", "status": "closed", "updated": "2026-12-01"},
        {"id": "NEW-01", "status": "active", "updated": "2026-12-02"},
    ]
    assert list(check_docs.review_warnings(rows, date(2026, 12, 15))) == [
        "OLD-01 (pilot, 14 days since review)"
    ]
    assert rows[0]["status"] == "pilot"
