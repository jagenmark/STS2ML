import hashlib
import json
from pathlib import Path

import pytest

from sts2rl.aggregation import aggregate_source
from sts2rl.native import digest


def source(root, sizes):
    game_key = "artifacts/upstreams/sts2-cli/lib/sts2.dll"
    config = dict(prefix="SOURCE", runs=len(sizes), evaluate=2, sampler="sam", ascension=8,
                  macro_sha256="abc", runtime_sha256={game_key: "xyz"})
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "status.json").write_text('{"stage":"complete"}', encoding="utf-8")
    paths, rows, files = [], [], {}
    for i, size in enumerate(sizes):
        run = root / f"run-{i:05d}"
        run.mkdir()
        group = digest(f"SOURCE{i:06d}")
        result = dict(status="complete", group=group, index=i)
        (run / "result.json").write_text(json.dumps(result), encoding="utf-8")
        part = [dict(group=group, sampler="sam", ascension=8, decision_index=j,
                     state={"note": "café 🃏", "value": -0.0}) for j in range(size)]
        raw = "".join(json.dumps(r, ensure_ascii=False) + "\r\n" for r in part).encode()
        path = run / "teacher.jsonl"
        path.write_bytes(raw)
        files[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        paths.append(path)
        rows.extend(part)
    split = {r["group"]: "train" for r in rows}
    report = dict(split=split, dataset_sha256=digest(rows))
    (root / "model").mkdir()
    (root / "model/report.json").write_text(json.dumps(report), encoding="utf-8")
    manifest = dict(report, experiment=str(root.resolve()), decisions=len(rows), files=files)
    return {**config, "prefix": "NEXT"}, (paths, split, manifest)


@pytest.mark.parametrize("sizes", [[], [0, 0], [0, 2, 0, 3, 0]])
def test_exact_aggregate_and_single_read(tmp_path, monkeypatch, sizes):
    config, expected = source(tmp_path, sizes)
    reads = []
    original = Path.open

    def track(path, *args, **kwargs):
        if path.name == "teacher.jsonl":
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    assert aggregate_source(tmp_path, config) == expected
    assert reads == expected[0]


def test_nonfinite_waits_for_later_validation(tmp_path):
    config, (paths, _, _) = source(tmp_path, [1, 1])
    paths[0].write_bytes(paths[0].read_bytes().replace(b"-0.0", b"NaN"))
    with pytest.raises(ValueError, match="Out of range float"):
        aggregate_source(tmp_path, config)
    paths[1].write_bytes(b"{}\r\n")
    with pytest.raises(ValueError, match="rows disagree"):
        aggregate_source(tmp_path, config)
    # Parsing the whole episode must still precede validating its first row.
    paths[1].write_bytes(b"{}\r\n{\r\n")
    with pytest.raises(json.JSONDecodeError):
        aggregate_source(tmp_path, config)
    paths[1].write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        aggregate_source(tmp_path, config)
    paths[1].with_name("result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete/mismatched episodes"):
        aggregate_source(tmp_path, config)


def test_empty_runs_excluded_from_split_but_reserved_for_overlap(tmp_path):
    config, _ = source(tmp_path, [0])
    with pytest.raises(ValueError, match="overlap"):
        aggregate_source(tmp_path, {**config, "prefix": "SOURCE"})
    report = tmp_path / "model/report.json"
    extra = {digest("SOURCE000000"): "train"}
    report.write_text(json.dumps(dict(dataset_sha256=digest([]), split=extra)), encoding="utf-8")
    with pytest.raises(ValueError, match="split does not match"):
        aggregate_source(tmp_path, config)
    report.write_text('{"dataset_sha256":"bad","split":{"extra":"train"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="differs from its fitted dataset"):
        aggregate_source(tmp_path, config)
