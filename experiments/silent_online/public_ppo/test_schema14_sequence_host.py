"""One private CPU process, no live deployment. Opt in with an offline converted copy."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

SOURCES = "897378d1b608353992b05ef1d7e9afb862baaa5070af503b5507f0340f320fa8"


def _build(root, project, dest, sdk):
    env = dict(os.environ, DOTNET_CLI_HOME=str(root), DOTNET_PROCESSOR_COUNT="1",
               DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", NUGET_PACKAGES=str(root / "packages"))
    subprocess.run([sdk, "build", project, "-c", "Release", "-o", dest, "-v:q",
                    "-m:1", "-p:UseSharedCompilation=false", "-p:NuGetAudit=false"],
                   env=env, cwd=root, check=True, timeout=100)


def _preview_host(folder, bundle, runtime, sdk):
    src = runtime / "src"
    paths = sorted(f for name in ("GodotStubs", "Sts2Headless") for f in (src / name).iterdir()
                   if f.suffix in (".cs", ".csproj"))
    digest = hashlib.sha256()
    for path in paths:
        data = path.read_bytes()
        digest.update(path.relative_to(src).as_posix().encode() + hashlib.sha256(data).digest())
        dest = folder / path.relative_to(runtime)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    assert digest.hexdigest() == SOURCES
    files = json.loads((runtime / "runtime.json").read_text(encoding="utf-8-sig"))["files"]
    (folder / "lib").mkdir()
    for path in (runtime / "lib").glob("*.dll"):
        target = folder / "lib" / path.name
        shutil.copyfile(path, target)
        assert bundle.sha(target) == files["lib/" + path.name]
    config = "<configuration><packageSources><clear /></packageSources></configuration>"
    (folder / "NuGet.Config").write_text(config)
    project = folder / "src/Sts2Headless"
    simulator = project / "RunSimulator.cs"
    source = simulator.read_text(encoding="utf-8-sig")
    anchor = "AddPublicCardDetails(c, cardInfo);"
    assert source.count(anchor) == 1
    simulator.write_text(source.replace(anchor, anchor +
                         "\n            AddSequencePreview(c, cardInfo, aliveEnemiesForTargeting);"), encoding="utf8")
    preview = Path(__file__).parent / "patch-v0114/OfflineSequencing.cs"
    shutil.copyfile(preview, project / preview.name)
    for lang in ("localization_eng", "localization_zhs"):
        (folder / lang).mkdir()
        for path in (runtime / lang).glob("*.json"):
            shutil.copyfile(path, folder / lang / path.name)
    host = project / "bin/Release/net9.0/Sts2Headless.dll"
    _build(folder, project / "Sts2Headless.csproj", host.parent, sdk)
    return host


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
