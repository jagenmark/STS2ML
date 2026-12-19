"""One private CPU process, no live deployment. Opt in with an offline converted copy."""
import json
import os
from pathlib import Path
import shutil

import pytest

from schema14_sequence_bundle import _build, _preview_host


@pytest.mark.skipif(not os.getenv("S14_SEQUENCE_CANDIDATE"), reason="Private Helmer checkpoint and SDK")
def test_private_host_replay(tmp_path, monkeypatch):
    from schema14_env import _COMBAT_RUNTIME
    from schema14_main import ROOT, OUT
    from schema14_sequence_replay import replay
    import schema14_save_bundle as bundle

    checkpoint = Path(os.environ["S14_SEQUENCE_CANDIDATE"]).resolve(strict=True)
    assert OUT.resolve() not in checkpoint.parents and ROOT.resolve() not in tmp_path.resolve().parents
    pinned = ROOT / "artifacts/perf06-map-sync1"
    verify = bundle.verify
    original = verify(pinned)
    sdk = ROOT / "artifacts/tools/dotnet/dotnet.exe"
    host = _preview_host(tmp_path, bundle, _COMBAT_RUNTIME, sdk)
    # Generate the same synchronized save helper, bound only to the private build.
    helper = tmp_path / "adapter"
    helper.mkdir()
    project = pinned / "build/Perf06Save.csproj"
    shutil.copyfile(project, helper / project.name)
    for path in (bundle.SYNC, bundle.AUDIT):
        shutil.copyfile(path, helper / path.name)
    source = bundle.source(sync=True)
    old = json.dumps(str(bundle.HOST))
    assert source.count(old) == 1
    (helper / "Program.cs").write_text(source.replace(old, json.dumps(str(host))), encoding="utf8")
    out = helper / "out"
    _build(tmp_path, helper / project.name, out, sdk)
    binaries = [host, host.with_name("GodotSharp.dll"), *(out / name for name in bundle.FILES)]
    hashes = {path: bundle.sha(path) for path in binaries}
    print("isolated binaries", {p.name: h for p, h in hashes.items()}, flush=True)

    def private_helper(folder):
        # Keep every original deployment check. Only this test process launches
        # the additional pair, whose bytes must stay fixed across all lanes.
        assert verify(folder) == original
        assert all(bundle.sha(p) == h for p, h in hashes.items())
        return out / bundle.BINARY

    baseline = replay(checkpoint)
    print("pinned", json.dumps(baseline), flush=True)
    assert baseline["previews"] == 0
    monkeypatch.setattr(bundle, "verify", private_helper)
    stats = replay(checkpoint)
    print(json.dumps(stats))
    assert stats["lanes"] == 24 and stats["previews"] > 0
    for key in ("active", "practice", "choices"):
        assert stats[key] == baseline[key]
