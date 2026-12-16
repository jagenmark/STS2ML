"""Private PIMC-06 host. Reconstruct revealed events before ordinary determinization."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pimc_ticket_host as ticket

t = ticket.t
BUILD = t.ART / "pimc-scaling-host1"
ANCHOR = "var prefix = Stopwatch.GetElapsedTime(prefixStart).TotalMilliseconds;"
# RestorePimc subsequently checks the whole public observation and calls
# PimcSampleWorld(world_seed, ...) again before a candidate can run.
REPLAY = """
        if (cmd.TryGetProperty("past", out var past))
        {
            if (Equals(result.GetValueOrDefault("type"), "error")) return result;
            sim.PimcSampleWorld(past.GetProperty("entry").GetUInt64(), root.Checkpoint);
            foreach (var played in past.GetProperty("actions").EnumerateArray())
            {
                if (played.GetProperty("cmd").GetString() != "action")
                    throw new InvalidOperationException("Bad past action");
                result = DispatchCommand(ref sim, played)!;
                Decorate(sim, result);
                if (Equals(result.GetValueOrDefault("type"), "error")) return result;
            }
        }
        """


def patch(source):
    anchor = ANCHOR if ANCHOR in source else ANCHOR.removeprefix("var ")
    final = 'sim.PimcSampleWorld(cmd.GetProperty("world_seed").GetUInt64(), root.Checkpoint);'
    t.require(source.count(anchor) == source.count(final) == 1 and
              source.index(anchor) < source.index("JsonElement.DeepEquals", source.index(anchor))
              < source.index(final), "Unexpected restore path")
    return source.replace(anchor, REPLAY + anchor)


def stage():
    import _winapi

    t.reserve(18)
    t.verify_runtime()
    t.verify(t.BASE / "runtime.json", t.BASE_SHA)
    src = t.BASE / "src"
    inputs = {p.relative_to(src).as_posix(): t.digest(p) for p in src.glob("*/*")
              if p.suffix in {".cs", ".csproj"}}
    t.require(hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest() == ticket.INPUTS,
              "Unexpected source")
    manifest = json.loads((t.RUNTIME / "runtime.json").read_bytes())
    BUILD.mkdir()
    for name, sha in manifest["files"].items():
        if not name.startswith("src/"):
            dest = BUILD / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(t.RUNTIME / name, dest)
            t.verify(dest, sha)
    for name, sha in inputs.items():
        dest = BUILD / "src" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, dest)
        t.verify(dest, sha)
    for name, transform in [("PimcSupport.cs", ticket.modify), ("Program.cs", patch)]:
        path = BUILD / "src/Sts2Headless" / name
        path.write_text(transform(path.read_text(encoding="utf-8-sig")), encoding="utf-8", newline="\n")
    sdk = t.ART / "tools/dotnet/dotnet.exe"
    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="1")
    subprocess.run([sdk, "build", "src/Sts2Headless/Sts2Headless.csproj", "-c", "Release", "-m:1",
                    "-p:UseSharedCompilation=false", "--disable-build-servers", "-p:NuGetAudit=false",
                    "-v:q"], cwd=BUILD, env=env, check=True)
    for name in manifest["files"]:
        if name.startswith("src/"):
            manifest["files"][name] = t.digest(BUILD / name)
    manifest.update(pimc_map_ticket=1, teacher_profile="pimc-scaling-host1",
                    scaling_source=t.digest(Path(__file__)))
    for link, target in t.links().items():
        dest = BUILD / link.relative_to(t.RUNTIME)
        dest.parent.mkdir(parents=True, exist_ok=True)
        actual = BUILD / "lib" if target == t.RUNTIME / "lib" else target
        _winapi.CreateJunction(str(actual.resolve(strict=True)), str(dest))
    proof = BUILD / "runtime.json"
    proof.write_bytes(json.dumps(manifest, sort_keys=True).encode())
    print("Manifest SHA", t.digest(proof))


def configure(pin):
    proof = BUILD / "runtime.json"
    t.verify(proof, pin)
    manifest = json.loads(proof.read_bytes())
    t.require(manifest["scaling_source"] == t.digest(Path(__file__)), "Changed host recipe")
    t.RUNTIME = BUILD
    t.ENV["PUBLIC_PATCH_RUNTIME"] = str(BUILD)
    t.HOST_SHA = manifest["files"][t.HOST]
    t.MANIFEST_SHA = pin
    t.PINS = dict(host=t.HOST_SHA, manifest=pin, actor=t.ACTOR_SHA)
    t.verify_runtime()
    t.configure()
    os.environ.pop("PUBLIC_SCHEMA13_ROW_REFS", None)
    import pimc_v2 as v
    import pimc_budget_panel as base
    from pimc_budget_variants import variants
    t.verify(base.MODEL, base.MODEL_SHA)
    schema, dll = v.configure_runtime(base.MODEL, BUILD)
    from policy_options import ACTIVE
    t.require(schema == 13 and dll.samefile(BUILD / t.ACTOR) and ACTIVE == {"commit_smith": True},
              "Unexpected bindings")
    return variants(v.Budget(lanes=1, batch_size=1, gamma=v.checkpoint_gamma(base.MODEL, 13)))["default"]
