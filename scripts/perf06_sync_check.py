"""Run a private contention test against the pinned adapter, without starting a game."""
import os
from pathlib import Path
import subprocess
import tempfile

from perf06_bench import ART, setup
from perf06_helper import check_other_jobs


def main():
    guard, _ = setup()
    from schema14_save_bundle import SYNC_DIR, GAME, SYNC, verify, source, sync_source
    from schema14_env import _COMBAT_RUNTIME
    folder = ART / SYNC_DIR
    verify(folder)
    check_other_jobs()
    dotnet = _COMBAT_RUNTIME/"client/artifacts/tools/dotnet/dotnet.exe"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        for name in ("Perf06Save.csproj", "NuGet.Config"):
            (work/name).write_bytes((folder/"build"/name).read_bytes())
        (work/SYNC.name).write_bytes(sync_source())
        program = source(True).split("CombatSync.Install(simulator);")[0] + """
CombatSync.Install(simulator);
Probe.Check();
static class Probe
{
    static object? Call(string method, params object?[] args) =>
        typeof(CombatSync).GetMethod(method, BindingFlags.Static | BindingFlags.NonPublic)!
            .Invoke(null, args);
    public static void Check()
    {
        var pile = new MegaCrit.Sts2.Core.Entities.Cards.CardPile(default);
        using var started = new ManualResetEventSlim();
        Call("Read", false);
        Call("Read", false);
        Call("EndRead", true);
        var writer = new Thread(() => { started.Set(); pile.Clear(); });
        writer.Start();
        if (!started.Wait(2000) || writer.Join(150)) throw new Exception("Writer crossed gate");
        try { pile.Clear(); throw new Exception("Reentrant write"); }
        catch (InvalidOperationException e) when (e.Message.StartsWith("Reentrant mutation")) {}
        Call("EndRead", true);
        if (!writer.Join(2000)) throw new Exception("Writer stayed blocked");
        pile.Clear();
        var selection = new Selection();
        typeof(CombatSync).GetField("pending", BindingFlags.Static | BindingFlags.NonPublic)!
            .SetValue(null, typeof(Selection).GetProperty("Pending")!.GetMethod);
        var action = new TaskCompletionSource();
        Call("Track", action.Task);
        Call("SettleCard", selection);
        if (action.Task.IsCompleted) throw new Exception("Selection changed action");
        selection.Pending = false;
        var worker = new Thread(() => { Thread.Sleep(100); action.SetResult(); });
        worker.Start();
        Call("SettleCard", selection);
        if (!action.Task.IsCompleted) throw new Exception("Early return");
        worker.Join();
        Console.Error.WriteLine("OK nested read, concurrent writer, reentry, prompt, completion");
    }
    class Selection { public bool Pending { get; set; } = true; }
}
"""
        (work/"Program.cs").write_text(program, encoding="utf8")
        env = dict(os.environ, STS2_LIB=str(GAME.parent), DOTNET_CLI_HOME=temp,
                   DOTNET_ROOT=str(dotnet.parent), DOTNET_PROCESSOR_COUNT="1",
                   DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1",
                   DOTNET_TieredCompilation="0", DOTNET_ReadyToRun="0")
        for args in (["build", "-c", "Release", "--disable-build-servers", "-m:1"],
                     ["bin/Release/net9.0/Perf06Save.dll"]):
            guard()
            subprocess.run([dotnet, *args], cwd=work, env=env, timeout=25,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS, check=True)


if __name__ == "__main__":
    main()
