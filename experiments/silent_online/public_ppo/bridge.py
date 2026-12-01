"""Build the additive public-slot export from the digest-pinned host."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from settings import REPO, CODE


def build():
    cert = REPO / "artifacts/csv44dev-v92-certification"
    manifest = json.loads((cert / "frozen-manifest.json").read_text())
    original = Path(manifest["native_host"])
    root = next(p for p in original.parents if p.name == "artifacts")
    sources = CODE / "bridge"
    tag = hashlib.sha256(
        (sources / "Program.cs").read_bytes() + (sources / "Export.csproj").read_bytes()
    ).hexdigest()[:16]
    cache = REPO / "artifacts" / ("silent-public-host-" + tag)
    relative = Path("src/Sts2Headless/bin/Curriculum/net9.0")
    final = cache / relative / original.name
    if final.exists():
        expected = (cache / "host.sha256").read_text()
        if hashlib.sha256(final.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Public host digest mismatch")
        return final
    dotnet = root / "tools/dotnet/dotnet.exe"
    cecil = REPO / "artifacts/tools/sts2-patcher/bin/Debug/net9.0/Mono.Cecil.dll"
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        tmp = Path(tmp)
        stage = tmp / "runtime"
        dest = stage / relative
        shutil.copytree(original.parent, dest)
        for locale in ("localization_eng", "localization_zhs"):
            shutil.copytree(original.parents[5] / locale, stage / locale)
        project = tmp / "bridge"
        shutil.copytree(sources, project, ignore=shutil.ignore_patterns("bin", "obj"))
        subprocess.run(
            [dotnet, "build", project / "Export.csproj", "-c", "Release", f"-p:CecilPath={cecil}"],
            check=True,
        )
        subprocess.run(
            [
                dotnet,
                project / "bin/Release/net9.0/Export.dll",
                original,
                dest / original.name,
                root / "upstreams/sts2-cli/lib/sts2.dll",
            ],
            check=True,
        )
        (stage / "host.sha256").write_text(
            hashlib.sha256((dest / original.name).read_bytes()).hexdigest()
        )
        try:
            stage.rename(cache)
        except FileExistsError:
            pass
    return final


if __name__ == "__main__":
    print(build())
