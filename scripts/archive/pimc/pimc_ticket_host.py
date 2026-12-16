"""Private fast18b build for PIMC-01. Carry Wongo's visible map state through save replay."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_teacher_fast18b as t

BUILD = t.ART / "pimc-budget-ticket1"
INPUTS = "f7b7b8ab42024cce305cacfa5590aa3a3d54b3c522b01094b71160ed5213c5e5"
HOST_SHA = "044508ce0bf2eaab03cd479ec066c2342bda4804c9db9329e85d85655d1f131b"
MANIFEST_SHA = "2c71f079c2475c677fcb83cf8368a9007f4e35074127be9be84dccfbb3623377"


def modify(source):
    a = "    internal static PimcRelicState Capture(RelicModel relic) =>"
    b = "MeltedTurnCounter = (int?)Counter(relic)?.GetValue(relic) };"
    c = "        if (MeltedTurnCounter is not int count) return;"
    t.require(all(source.count(x) == 1 for x in (a, b, c)), "Unexpected fast18b source")
    return source.replace(a, '''    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public decimal? TicketRemaining { get; init; }

''' + a).replace(b, '''MeltedTurnCounter = (int?)Counter(relic)?.GetValue(relic),
            TicketRemaining = relic.Id.ToString() == "RELIC.WONGOS_MYSTERY_TICKET"
                ? relic.DynamicVars["RemainingCombats"].BaseValue : null };''').replace(c, '''        if (TicketRemaining is decimal remaining)
        {
            if (Id != "RELIC.WONGOS_MYSTERY_TICKET" || remaining < 0 || remaining > 5)
                throw new InvalidOperationException("Invalid mystery ticket state");
            relic.DynamicVars["RemainingCombats"].BaseValue = remaining;
        }
''' + c)


def bind():
    """Only rebind the standalone launcher process. Never stage via this function."""
    t.require(HOST_SHA and MANIFEST_SHA, "Unpinned host")
    t.RUNTIME = BUILD
    t.ENV["PUBLIC_PATCH_RUNTIME"] = str(BUILD)
    t.HOST_SHA = HOST_SHA
    t.MANIFEST_SHA = MANIFEST_SHA
    t.PINS = dict(manifest=MANIFEST_SHA, host=HOST_SHA, actor=t.ACTOR_SHA)


def stage():
    import _winapi

    t.reserve(23.4)
    t.verify_runtime()
    t.verify(t.BASE / "runtime.json", t.BASE_SHA)
    src = t.BASE / "src"
    inputs = {p.relative_to(src).as_posix(): t.digest(p) for p in src.glob("*/*")
              if p.suffix in {".cs", ".csproj"}}
    t.require(hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest() == INPUTS, "Build source changed")
    manifest = json.loads((t.RUNTIME / "runtime.json").read_bytes())
    BUILD.mkdir()
    for name, sha in manifest["files"].items():
        if not name.startswith("src/"):
            out = BUILD / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(t.RUNTIME / name, out)
            t.verify(out, sha)
    for name, sha in inputs.items():
        out = BUILD / "src" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, out)
        t.verify(out, sha)
    file = BUILD / "src/Sts2Headless/PimcSupport.cs"
    file.write_text(modify(file.read_text(encoding="utf-8-sig")), encoding="utf-8", newline="\n")
    sdk = t.ART / "tools/dotnet/dotnet.exe"
    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="1")
    subprocess.run([sdk, "build", "src/Sts2Headless/Sts2Headless.csproj", "-c", "Release", "-m:1",
                    "-p:UseSharedCompilation=false", "--disable-build-servers", "-p:NuGetAudit=false",
                    "-v:q"], cwd=BUILD, env=env, check=True)
    for name in manifest["files"]:
        if name.startswith("src/"):
            manifest["files"][name] = t.digest(BUILD / name)
    manifest["pimc_map_ticket"] = 1
    manifest["teacher_profile"] = "pimc-budget-ticket1"
    for link, target in t.links().items():
        dest = BUILD / link.relative_to(t.RUNTIME)
        dest.parent.mkdir(parents=True, exist_ok=True)
        actual = BUILD / "lib" if target == t.RUNTIME / "lib" else target
        _winapi.CreateJunction(str(actual.resolve(strict=True)), str(dest))
    proof = BUILD / "runtime.json"
    proof.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())
    print(t.digest(BUILD / t.HOST), t.digest(proof))
    bind()
    t.verify_runtime()


if __name__ == "__main__":
    stage()
