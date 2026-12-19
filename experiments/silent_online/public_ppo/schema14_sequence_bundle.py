"""Build a relocatable ARCH-15 host and synchronized adapter outside active bundles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import schema14_save_bundle as bundle
from schema14_env import _COMBAT_RUNTIME, _DLL

NAME = "perf06-sequence-v1"
SIGNATURE = "5eccba6796054fb5d3ccc3e48e5475c4665518df9d67f018e915c01dba98582b"
PREVIEW = Path(__file__).parent / "patch-v0114/OfflineSequencing.cs"
SOURCES = "897378d1b608353992b05ef1d7e9afb862baaa5070af503b5507f0340f320fa8"


def _build(root, project, dest, sdk):
    env = dict(os.environ, DOTNET_CLI_HOME=str(root), DOTNET_PROCESSOR_COUNT="1",
               DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", NUGET_PACKAGES=str(root / "packages"))
    subprocess.run([sdk, "build", project, "-c", "Release", "-o", dest, "-v:q",
                    "-m:1", "-p:UseSharedCompilation=false", "-p:NuGetAudit=false"],
                   env=env, cwd=root, check=True, timeout=100)


def _preview_host(folder, bundle, runtime, sdk, extension=None):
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
    if digest.hexdigest() != SOURCES:
        raise ValueError("Unexpected combat-v2 sources")
    files = json.loads((runtime / "runtime.json").read_text(encoding="utf-8-sig"))["files"]
    (folder / "lib").mkdir()
    for path in (runtime / "lib").glob("*.dll"):
        target = folder / "lib" / path.name
        shutil.copyfile(path, target)
        if bundle.sha(target) != files["lib/" + path.name]:
            raise ValueError("Invalid combat-v2 dependency")
    config = "<configuration><packageSources><clear /></packageSources></configuration>"
    (folder / "NuGet.Config").write_text(config)
    project = folder / "src/Sts2Headless"
    simulator = project / "RunSimulator.cs"
    source = simulator.read_text(encoding="utf-8-sig")
    anchor = "AddPublicCardDetails(c, cardInfo);"
    if source.count(anchor) != 1:
        raise ValueError("Ambiguous hand preview insertion")
    simulator.write_text(source.replace(anchor, anchor +
                         "\n            AddSequencePreview(c, cardInfo, aliveEnemiesForTargeting);"), encoding="utf8")
    preview = Path(__file__).parent / "patch-v0114/OfflineSequencing.cs"
    shutil.copyfile(preview, project / preview.name)
    if extension:
        extension(project, simulator)
    for lang in ("localization_eng", "localization_zhs"):
        (folder / lang).mkdir()
        for path in (runtime / lang).glob("*.json"):
            shutil.copyfile(path, folder / lang / path.name)
    host = project / "bin/Release/net9.0/Sts2Headless.dll"
    _build(folder, project / "Sts2Headless.csproj", host.parent, sdk)
    return host


def _adapter():
    source = bundle.source(sync=True)
    old = json.dumps(str(bundle.HOST))
    if source.count(old) != 1:
        raise ValueError("Missing staging host")
    target = f'Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../{_DLL}"))'
    return source.replace(old, target)


def _inputs():
    return dict(base=bundle.identity(sync=True), sources=SOURCES,
                adapter=hashlib.sha256(_adapter().encode()).hexdigest(),
                preview=hashlib.sha256(PREVIEW.read_text(encoding="utf8").encode()).hexdigest())


def fingerprint(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or path.resolve(strict=True) != path:
            raise ValueError("Unexpected link in sequence bundle")
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = bundle.sha(path)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify(folder):
    if (folder.name != NAME or fingerprint(folder) != SIGNATURE
            or json.loads((folder / "sequence.json").read_bytes()) != _inputs()):
        raise ValueError("Unverified sequencing host or adapter")
    return folder / "host" / bundle.BINARY


def stage(destination, *, name_override=NAME, extension=None, inputs=_inputs):
    root = _COMBAT_RUNTIME.parent
    if destination.name != name_override or destination.exists():
        raise ValueError("Require a fresh sequencing bundle path")
    destination = destination.resolve()
    sdk = root / "tools/dotnet/dotnet.exe"
    pinned = root / bundle.SYNC_DIR
    bundle.verify(pinned)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        work = Path(scratch)
        host = _preview_host(work, bundle, _COMBAT_RUNTIME, sdk, extension)
        adapter = work / "adapter"
        adapter.mkdir()
        proj = pinned / "build/Perf06Save.csproj"
        for path in (proj, bundle.SYNC, bundle.AUDIT):
            shutil.copyfile(path, adapter / path.name)
        (adapter / "Program.cs").write_text(_adapter(), encoding="utf8")
        _build(work, adapter / proj.name, adapter / "out", sdk)
        result = work / name_override
        (result / "host").mkdir(parents=True)
        for name in bundle.FILES:
            shutil.copyfile(adapter / "out" / name, result / "host" / name)
        (result / _DLL).parent.mkdir(parents=True)
        for path in (host, host.with_name("GodotSharp.dll")):
            shutil.copyfile(path, (result / _DLL).parent / path.name)
        for lang in ("localization_eng", "localization_zhs"):
            (work / lang).rename(result / lang)
        (result / "sequence.json").write_bytes(json.dumps(inputs(), sort_keys=True).encode())
        digest = fingerprint(result)
        result.rename(destination)
        return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(stage(args.destination))
