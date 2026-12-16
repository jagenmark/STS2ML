"""Compile the isolated, opt-in practice adapter. Never launches a game."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from xml.sax.saxutils import escape

from perf06_bench import setup


def check_other_jobs(expected=24):
    import psutil
    count = 0
    for proc in psutil.process_iter(["name", "pid"]):
        if proc.pid == os.getpid():
            continue
        name = (proc.info["name"] or "").lower()
        if name == "dotnet.exe":
            count += 1
        if name in ("python.exe", "python3.exe", "pythonw.exe", "py.exe"):
            try:
                args = proc.cmdline()
            except psutil.NoSuchProcess:
                continue
            if any(s.endswith(".py") and any(w in s.lower() for w in
                   ("eval", "pytest", "test_", "probe", "bench", "trial", "perf06_compare"))
                   for s in args) or "pytest" in args:
                raise RuntimeError(f"Yield to other test or evaluation ({proc.pid})")
    if count != expected:
        raise RuntimeError(f"Unexpected active engine count {count}")


def build(folder, guard):
    from schema14_cpu import private_dir
    from schema14_save_bundle import HOST, GAME, FILES, AUDIT, identity, source, sha, verify
    from schema14_env import _COMBAT_RUNTIME
    directory = private_dir(folder)
    output = directory/"host"
    manifest = directory/"save-helper.json"
    if output.exists() or manifest.exists():
        raise FileExistsError("Use a fresh private directory")
    check_other_jobs()
    guard()
    from schema14_save_bundle import SYNC, SYNC_DIR, HARMONY, sync_source
    sync = directory.name == SYNC_DIR
    origin = identity(sync)
    work = directory/"build"
    work.mkdir()
    temp = work/"tmp"
    temp.mkdir()
    sources = {"sts2": GAME, "GodotSharp": HOST.with_name("GodotSharp.dll")}
    if sync:
        sources["0Harmony"] = HARMONY
        (work/SYNC.name).write_bytes(sync_source())
    refs = "".join(f'<Reference Include="{name}"><HintPath>{escape(str(dll))}</HintPath>'
                   '<Private>false</Private></Reference>' for name, dll in sources.items())
    project = work/"Perf06Save.csproj"
    project.write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net9.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <UseAppHost>false</UseAppHost>
    <UseSharedCompilation>false</UseSharedCompilation>
    <BuildInParallel>false</BuildInParallel>
    <NuGetAudit>false</NuGetAudit>
  </PropertyGroup>
  <ItemGroup>{refs}</ItemGroup>
</Project>""", encoding="utf-8")
    (work/"Program.cs").write_text(source(sync), encoding="utf-8")
    shutil.copyfile(AUDIT, work/AUDIT.name)
    (work/"NuGet.Config").write_text(
        "<configuration><packageSources><clear /></packageSources></configuration>", encoding="utf-8")
    dotnet = _COMBAT_RUNTIME/"client/artifacts/tools/dotnet"
    env = dict(os.environ, DOTNET_ROOT=str(dotnet), DOTNET_CLI_HOME=str(work),
               DOTNET_PROCESSOR_COUNT="1", DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1",
               DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="1", MSBUILDDISABLENODEREUSE="1",
               NUGET_PACKAGES=str(work/"packages"), NUGET_HTTP_CACHE_PATH=str(work/"http"),
               NUGET_PLUGINS_CACHE_PATH=str(work/"plugins"), TMP=str(temp), TEMP=str(temp))
    check_other_jobs()
    print(guard())
    subprocess.run([dotnet/"dotnet.exe", "build", project, "-o", output, "-c", "Release",
                    "-m:1", "-nodeReuse:false", "--disable-build-servers", "--nologo",
                    "-p:UseSharedCompilation=false", "-p:ConcurrentBuild=false"], cwd=work, env=env,
                   creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS, timeout=30, check=True)
    guard()
    with manifest.open("x", encoding="utf-8") as file:
        json.dump(dict(**origin, files={f: sha(output/f) for f in FILES}), file, indent=2)
    return verify(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    guard, _ = setup()
    print(build(args.folder, guard))
