using System.Reflection;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Cards;

// Each adapter process owns one simulator. Never wait for the executor while
// holding the pile gate: completing that task can itself require a pile write.
internal static class CombatSync
{
    static readonly object Gate = new();
    static MethodInfo pending = null!, pump = null!;
    static object context = null!;
    [ThreadStatic] static int exporting;

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static void Install(Type simulator)
    {
        const BindingFlags hidden = BindingFlags.Instance | BindingFlags.NonPublic;
        pending = simulator.GetProperty("HasPendingSelection", hidden)!.GetMethod!;
        context = simulator.GetField("_syncCtx", BindingFlags.Static | BindingFlags.NonPublic)!.GetValue(null)!;
        pump = context.GetType().GetMethod("Pump")!;
        var harmony = new Harmony("sts2ml.schema14.cardexport.v1");
        HarmonyMethod Patch(string name) => new HarmonyMethod(typeof(CombatSync), name);
        foreach (var name in new[] { "AddInternal", "RemoveInternal", "Clear",
                     "MoveToBottomInternal", "MoveToTopInternal", "RandomizeOrderInternal" })
        {
            var method = typeof(CardPile).GetMethod(name, BindingFlags.Public | BindingFlags.Instance)
                ?? throw new MissingMethodException(name);
            harmony.Patch(method, prefix: Patch(nameof(Write)), finalizer: Patch(nameof(Release)));
        }
        harmony.Patch(AccessTools.Method(typeof(MegaCrit.Sts2.Core.GameActions.PlayCardAction),
                                            "ExecuteAction"), postfix: Patch(nameof(Track)));
        harmony.Patch(simulator.GetMethod("WaitForActionExecutor", hidden)!,
                      postfix: Patch(nameof(SettleCard)));
        harmony.Patch(simulator.GetMethod("CleanUp")!, postfix: Patch(nameof(Reset)));
        harmony.Patch(simulator.GetMethod("AddTrainingDecisionDetails")!,
                      prefix: Patch(nameof(Read)), finalizer: Patch(nameof(EndRead)));
        harmony.Patch(simulator.GetMethod("CombatPlayState", hidden)!,
                      prefix: Patch(nameof(Read)), finalizer: Patch(nameof(EndRead)));
    }

    static volatile Task? card;
    static void Track(Task __result) => card = __result;

    static void Enter(ref bool held)
    {
        Monitor.TryEnter(Gate, 5000, ref held);
        if (!held) throw new TimeoutException("Combat pile gate blocked");
    }

    static void Write(ref bool __state)
    {
        if (exporting != 0) throw new InvalidOperationException("Reentrant mutation during combat export");
        Enter(ref __state);
    }

    static void Release(bool __state)
    {
        if (__state) Monitor.Exit(Gate);
    }

    static void Reset() => card = null;

    // The executor can pause for a selection while ExecuteAction is incomplete.
    // Wait outside Gate and let DetectDecisionPoint route the resulting prompt.
    static void SettleCard(object __instance)
    {
        if (card is not { IsCompleted: false }) return;
        var deadline = Environment.TickCount64 + 5000;
        while (card is { IsCompleted: false })
        {
            if ((bool)pending.Invoke(__instance, null)!) return;
            if (Environment.TickCount64 >= deadline)
                throw new TimeoutException("Unsettled card action before export");
            pump.Invoke(context, null);
            if (card is { IsCompleted: false }) Thread.Sleep(1);
        }
    }

    static void Read(ref bool __state)
    {
        Enter(ref __state);
        exporting++;
    }

    static void EndRead(bool __state)
    {
        if (__state) exporting--;
        Release(__state);
    }
}
