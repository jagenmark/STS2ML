"""Run the repository native probes against either already-built game runtime."""

import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

out = Path(__file__).resolve().parent
repo = out.parents[1]
game_root, host, configuration, label = sys.argv[1:]
game_root, host = Path(game_root).resolve(), Path(host).resolve()
dotnet = repo / "artifacts/tools/dotnet/dotnet.exe"

for group in ("native", "native-events"):
    project = out / f"native-probe-{label}-{group}"
    project.mkdir(exist_ok=True)
    binary = host / f"src/Sts2Headless/bin/{configuration}/net9.0"
    lib = game_root / "artifacts/upstreams/sts2-cli/lib"
    result = host / f"src/Sts2Headless/bin/Probe-{label}-{group}/net9.0"
    (project / "Program.cs").write_bytes((repo / f"tests/{group}/Program.cs").read_bytes())
    refs = "\n".join(
        f'<Reference Include="{name}"><HintPath>{escape(str(folder / (name + ".dll")))}</HintPath>'
        f'<Private>{copy}</Private></Reference>'
        for folder, name, copy in (
            (binary, "Sts2Headless", "true"), (binary, "GodotSharp", "true"),
            (lib, "sts2", "false"), (lib, "0Harmony", "false"),
        )
    )
    (project / "Probe.csproj").write_text(f"""
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net9.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <OutputPath>{escape(str(result))}</OutputPath>
    <AppendTargetFrameworkToOutputPath>false</AppendTargetFrameworkToOutputPath>
  </PropertyGroup>
  <ItemGroup>{refs}</ItemGroup>
</Project>
""", encoding="utf-8")
    # Use a distinct probe path to preserve the runtime manifest and host assets.
    with (out / f"{group}-{label}.log").open("w", encoding="utf-8") as log:
        subprocess.run([dotnet, "run", "--project", project / "Probe.csproj", "-c", "Release",
                        "--", game_root], stdout=log, stderr=subprocess.STDOUT, check=True)
