"""Reproduce the two Knowledge Demon decision bugs on the optimized engine."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import PATCH_RUNTIME, REPO, runtime_host


@pytest.mark.skipif(PATCH_RUNTIME is None, reason="Set PUBLIC_PATCH_RUNTIME to built v0.114.0")
def test_knowledge_demon_with_tools_of_the_trade(tmp_path):
    host = runtime_host(PATCH_RUNTIME)
    assert host.parent.parent.name == "Release"
    dotnet = REPO / "artifacts/tools/dotnet/dotnet.exe"
    probe = PATCH_RUNTIME / "tests/EngineProbe"
    built = subprocess.run(
        [dotnet, "build", probe / "EngineProbe.csproj", "-c", "Release", "--nologo", "-m:1"],
        capture_output=True, text=True, timeout=120,
    )
    assert built.returncode == 0, built.stdout + built.stderr

    disassembly = tmp_path / "jit.txt"
    result = subprocess.run(
        [dotnet, probe / "bin/Release/net9.0/EngineProbe.dll", PATCH_RUNTIME, "knowledge-demon", "Release"],
        cwd=PATCH_RUNTIME, capture_output=True, text=True, encoding="utf-8", timeout=60,
        env=dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_JitDisasm="Sts2Headless.RunSimulator:DetectDecisionPoint",
                 DOTNET_JitStdOutFile=str(disassembly)),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FullOpts code" in disassembly.read_text(encoding="utf-8")
    receipt = json.loads(result.stdout.splitlines()[-1])
    assert receipt == dict(scenario="knowledge-demon", round=6, curseOptions=2,
                           stalePlayStarts=0, defendPlayStarts=1, survivorPlayStarts=1)
