using System.Diagnostics;
using System.Reflection;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// Separate from the teacher's pending source (which describes the initiating command).
internal static class SelectionSidecar
{
    private sealed record Trigger(string Entry, string Caller, AbstractModel? Model, int? Amount = null);
    private static readonly AsyncLocal<Trigger?> Scope = new();
    private static readonly AsyncLocal<CardModel?> Playing = new();
    private static int serial;

    public static void Install()
    {
        if (Environment.GetEnvironmentVariable("STS2_SELECTION_FILE") == null) return;
        var harmony = new Harmony("sts2headless.schema15.selection");
        HarmonyMethod Hook(string name) => new(typeof(SelectionSidecar), name);
        foreach (var method in typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static))
            if (method.Name.StartsWith("From") && method.Name != "FromChooseABundleScreen")
                harmony.Patch(method, prefix: Hook(nameof(Enter)), finalizer: Hook(nameof(Exit)));

        // Pile and choose screens have no source parameter. Preserve the actual
        // card instance across awaits in the caller, including upgrade level.
        foreach (var name in new string[] { /*PLAYERS*/ })
        {
            var type = typeof(CardModel).Assembly.GetType("MegaCrit.Sts2.Core.Models.Cards." + name);
            if (type != null && AccessTools.DeclaredMethod(type, "OnPlay") is MethodInfo play)
                harmony.Patch(play, prefix: Hook(nameof(Play)), finalizer: Hook(nameof(Played)));
        }
    }

    private static void Play(CardModel __instance, out CardModel? __state)
    {
        __state = Playing.Value;
        Playing.Value = __instance;
    }

    private static void Played(CardModel? __state) => Playing.Value = __state;

    private static void Enter(MethodBase __originalMethod, object[] __args, out Trigger? __state)
    {
        __state = Scope.Value;
        // Nested overloads (especially removal -> generic and discard -> hand)
        // are implementation details of the outer public hook.
        if (__state != null) return;
        var entry = __originalMethod.Name;
        var source = entry.StartsWith("FromHand") ? __args.OfType<AbstractModel>().SingleOrDefault() : null;
        var caller = source?.GetType().Name ?? Caller();
        if (Playing.Value?.GetType().Name == caller) source = Playing.Value;
        Scope.Value = new(entry, caller, source,
            entry == "FromDeckForEnchantment" ? __args.OfType<int>().Single() : null);
    }

    private static string Caller()
    {
        foreach (var frame in new StackTrace(false).GetFrames())
        {
            var type = frame.GetMethod()?.DeclaringType;
            if (type == null || type.Assembly != typeof(CardSelectCmd).Assembly) continue;
            while (type.DeclaringType != null) type = type.DeclaringType;
            if (type != typeof(CardSelectCmd)) return type.Name;
        }
        return "";
    }

    private static void Exit(Trigger? __state) => Scope.Value = __state;

    public static void Publish(IEnumerable<CardModel> options, int min, int max, bool bundle = false)
    {
        var path = Environment.GetEnvironmentVariable("STS2_SELECTION_FILE");
        if (path == null) return;
        var t = bundle ? new Trigger("FromChooseABundleScreen", Caller(), null) : Scope.Value;
        var id = t?.Model?.Id.ToString() ?? (t?.Caller switch
        {
/*CALLERS*/
            _ => null
        });
        var card = t?.Model as CardModel;
        var amounts = new Dictionary<string, int> { ["count"] = max };
        if (t?.Amount != null) amounts["amount"] = t.Amount.Value;
        if (t?.Model is PowerModel power) amounts["amount"] = power.Amount;
        if (t?.Model is RelicModel relic && t.Caller == "ToastyMittens")
            amounts["strength"] = relic.DynamicVars.Strength.IntValue;
        if (t?.Caller == "TyrannyPower") amounts["strength"] = 0;
        if (card != null)
        {
            switch (t!.Caller)
            {
                case "DualWield": amounts["copies"] = card.DynamicVars.Cards.IntValue; break;
                case "HeirloomHammer": amounts["copies"] = 1; break;
                case "Brand": amounts["strength"] = card.DynamicVars.Strength.IntValue; break;
                case "BurningPact": amounts["draw"] = card.DynamicVars.Cards.IntValue; break;
                case "Scavenge": amounts["buffs"] = card.DynamicVars.Energy.IntValue; break;
                case "Nightmare": amounts["copies"] = 3; break;
            }
        }
        var record = new { serial = Interlocked.Increment(ref serial), entry = t?.Entry,
            caller = t?.Caller, id, family = id?.Split('.')[0], level = card?.CurrentUpgradeLevel,
            amounts, min, max, options = options.Select(c => c.Id.ToString()).ToArray() };
        File.AppendAllText(path, JsonSerializer.Serialize(record) + "\n");
    }
}
