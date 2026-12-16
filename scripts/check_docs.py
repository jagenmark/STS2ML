"""Check repository documentation and render the experiment register. No run access."""
import argparse
from datetime import date
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
INDEX = "docs/experiments/README.md"
SOURCE = "docs/experiments/registry.json"
SECTIONS = {
    "active": "In progress",
    "planned": "Planned trials",
    "hypothesis": "Hypotheses",
    "pilot": "Pilots awaiting a decision",
    "live": "Adopted changes",
    "closed": "Closed trials",
}
NAV_BYTE_LIMITS = {
    "AGENTS.md": 16384,
    "PROJECT_STATUS.md": 8192,
    "docs/README.md": 10240,
    "experiments/silent_online/public_ppo/README.md": 12288,
}
MAX_DOCS_ROOT_MD = 35


def english(text):
    # A regression guard for historical Swedish prose. Human review still matters.
    return not re.search(r"\b(?:och|även|för|från|till|medan|inte|körning|beslut|träning|att|eller|utan|vinster)\b", text, re.I)


def render(data, files):
    if (type(data["schema_version"]) is not int or data["schema_version"] != 1
            or not isinstance(data["experiments"], list) or not data["experiments"]):
        raise ValueError("Expected a non-empty v1 experiment register")
    lines = ["# Experiment register", "",
             "Edit [registry.json](registry.json), then run `py -3.14 scripts/check_docs.py --write`. "
             "The dashboard uses the same records. The review date refers to this entry, not the last training update.",
             "", "[Roadmap](../roadmap.md) · [Evaluation](../evaluation.md) · [Research backlog](../ideas.md)", ""]
    seen = set()
    for item in data["experiments"]:
        key = item["id"]
        if not re.fullmatch(r"[A-Z]+-\d{2,}", key) or key in seen:
            raise ValueError(f"Invalid or duplicate ID {key}")
        seen.add(key)
        reviewed = date.fromisoformat(item["updated"])
        if reviewed.isoformat() != item["updated"] or reviewed > date.today():
            raise ValueError(f"{key} needs a review date in YYYY-MM-DD format through today")
        if item["status"] not in SECTIONS or not isinstance(item["evidence"], list) or not item["evidence"]:
            raise ValueError(f"{key} needs a supported status and evidence")
        for path in item["evidence"]:
            if path not in files or ":" in path or "\\" in path or set(path.split("/")) & {"", ".", ".."}:
                raise ValueError(f"{key} missing evidence {path}")
        for field in ("why", "title", "next", "result", "expectation"):
            value = item[field]
            if field in ("result", "expectation") and value is None:
                continue
            if not isinstance(value, str) or not value.strip() or not english(value):
                raise ValueError(f"Check {key} {field}")
        if not (item["result"] or item["expectation"]):
            raise ValueError(f"{key} needs a finding or an explicit expectation")
    for status, title in SECTIONS.items():
        lines.extend([f"## {title}", ""])
        for item in data["experiments"]:
            if item["status"] != status:
                continue
            lines.extend([f"### {item['id']} · {item['title']}", "", item["why"], ""])
            for field, label in (("result", "Observed"), ("expectation", "Expected"), ("next", "Next")):
                if item[field]:
                    lines.extend([f"**{label}** — {item[field]}", ""])
            links = [f"[{PurePosixPath(p).stem}](../../{p})" for p in item["evidence"]]
            lines.extend([f"Reviewed {item['updated']} · " + " · ".join(links), ""])
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the Markdown register")
    args = parser.parse_args()
    files = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")) - {""}
    try:
        data = json.loads((ROOT / SOURCE).read_text(encoding="utf-8"))
        expected = render(data, files)
    except (KeyError, ValueError, TypeError) as error:
        raise SystemExit(f"Invalid {SOURCE}: {error}") from None
    if args.write:
        (ROOT / INDEX).write_text(expected, encoding="utf-8", newline="\n")
    errors = []
    if (ROOT / INDEX).read_text(encoding="utf-8") != expected:
        errors.append("Stale register. Run scripts/check_docs.py --write")
    edges = {}
    for name in sorted(files):
        if not name.lower().endswith(".md"):
            continue
        edges[name] = set()
        source = (ROOT / name).read_text(encoding="utf-8")
        prose = re.sub(r"```.*?```|`[^`\n]*`", "", source, flags=re.S)
        if not english(prose):
            errors.append(f"{name} may contain non-English prose")
        for link in re.findall(r"\]\(([^)\s]+)", prose):
            path = unquote(link.split("#")[0])
            if not path or path.startswith(("https://", "http://", "mailto:")):
                continue
            dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            if dest in files and (ROOT / dest).is_file():
                edges[name].add(dest)
            elif not any(f.startswith(dest + "/") for f in files):
                errors.append(f"{name} links to missing or untracked {dest}")
    reached = set()
    todo = ["README.md"]
    while todo:
        current = todo.pop()
        if current not in reached:
            reached.add(current)
            todo.extend(edges.get(current, ()))
    errors.extend(f"Unreachable from README.md: {f}" for f in sorted(edges.keys() - reached))
    for nav_path, limit in NAV_BYTE_LIMITS.items():
        if nav_path in files:
            size = (ROOT / nav_path).stat().st_size
            if size > limit:
                errors.append(
                    f"{nav_path} is {size} bytes (limit {limit}); update in place and move history to docs/changelog.md or docs/archive/"
                )
    root_docs = [f for f in files if f.startswith("docs/") and f.count("/") == 1 and f.lower().endswith(".md")]
    if len(root_docs) > MAX_DOCS_ROOT_MD:
        errors.append(
            f"docs/ root has {len(root_docs)} Markdown files (limit {MAX_DOCS_ROOT_MD}); archive closed reports under docs/archive/"
        )
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(edges)} Markdown files and {len(data['experiments'])} experiments.")


if __name__ == "__main__":
    main()
