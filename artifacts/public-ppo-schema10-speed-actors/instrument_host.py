"""Build a profiling-only source overlay for the pinned C# host."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

runtime = Path(sys.argv[1]).resolve()
source = runtime / "src/Sts2Headless"


def insert_scopes(filename, names):
    path = source / filename
    content = path.read_text(encoding="utf-8")
    for method in names.split():
        pattern = rf"(    (?:private|public) [^\n]+? {method}\([^\n]*\)\n    \{{\n)"
        content, n = re.subn(pattern, r"\1        using var observationTimer = new ObservationTimer();\n", content)
        assert n == 1, (method, n)
    path.write_text(content, encoding="utf-8")


insert_scopes("RunSimulator.cs", """
    CombatPlayState MapSelectState CardRewardState EventChoiceState
    RestSiteState ShopState GameOverState PlayerSummary GetFullMap
""")
insert_scopes("TrainingSupport.cs", "AddTrainingDecisionDetails")
path = source / "Program.cs"
content = path.read_text(encoding="utf-8")
content = content.replace("using System.Reflection;", "using System.Diagnostics;\nusing System.Reflection;")
content = content.replace("class Program", """
internal struct ObservationTimer : IDisposable
{
    private static int depth;
    internal static long Ticks;
    private readonly long start;
    public ObservationTimer() => start = depth++ == 0 ? Stopwatch.GetTimestamp() : 0;
    public void Dispose()
    {
        if (--depth == 0) Ticks += Stopwatch.GetTimestamp() - start;
    }
}

class Program""")
content = content.replace("        string? line;", """
        var path = Environment.GetEnvironmentVariable("STS2_PROFILE_DIR")!;
        using var profile = new StreamWriter(Path.Combine(path, $"host-{Environment.ProcessId}.tsv"));
        string? line;""")
content = content.replace("            Dictionary<string, object?>? result;",
                          """            var start = Stopwatch.GetTimestamp();
            ObservationTimer.Ticks = 0;
            string? request = null;
            Dictionary<string, object?>? result;""")
content = content.replace('                var cmd = JsonSerializer.Deserialize<JsonElement>(line);',
                          '''                var cmd = JsonSerializer.Deserialize<JsonElement>(line);
                request = cmd.GetProperty("cmd").GetString();
                if (request == "action") request = cmd.GetProperty("action").GetString();''')
content = content.replace("                WriteLine(result);",
                          """                var step = Stopwatch.GetTimestamp();
                WriteLine(result);
                var io = Stopwatch.GetTimestamp();
                profile.WriteLine($"{stopwatchNanos(step - start - ObservationTimer.Ticks)}\\t{stopwatchNanos(ObservationTimer.Ticks)}\\t{stopwatchNanos(io - step)}\\t{LastResponseBytes}\\t{(double)io / Stopwatch.Frequency:R}\\t{result.GetValueOrDefault("decision")}\\t{request}");
                profile.Flush();""")
content = content.replace("    static void WriteLine", """    static long stopwatchNanos(long ticks) => ticks * 1_000_000_000 / Stopwatch.Frequency;

    private static int LastResponseBytes;
    static void WriteLine""")
content = content.replace("        Console.Out.WriteLine(JsonSerializer.Serialize(data, JsonOpts));",
                          """        var json = JsonSerializer.Serialize(data, JsonOpts);
        LastResponseBytes = json.Length + 1;
        Console.Out.WriteLine(json);""")
content = content.replace("            Output.Write(OutputBuffer.WrittenSpan);",
                          "            LastResponseBytes = OutputBuffer.WrittenCount;\n            Output.Write(OutputBuffer.WrittenSpan);")
path.write_text(content, encoding="utf-8")
dotnet = Path(__file__).resolve().parents[2] / "artifacts" / "tools/dotnet/dotnet.exe"
subprocess.run([dotnet, "build", source / "Sts2Headless.csproj", "-c", "Curriculum", "--nologo"], check=True)
manifest = runtime / "runtime.json"
data = json.loads(manifest.read_text(encoding="utf-8-sig"))
for name in data["files"]:
    if "Sts2Headless/bin/" in name:
        data["files"][name] = hashlib.sha256((runtime / name).read_bytes()).hexdigest()
manifest.write_text(json.dumps(data))
