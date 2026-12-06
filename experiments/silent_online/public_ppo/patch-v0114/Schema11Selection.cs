using System.Reflection;
using System.Threading;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

internal sealed record PublicCardSelection(string Kind, string? Enchantment = null, int? Amount = null)
{
    public Dictionary<string, object?> Export() => new()
    {
        ["kind"] = Kind,
        ["enchantment_id"] = Enchantment,
        ["amount"] = Amount,
    };
}

internal static class Schema11Selection
{
    private static readonly AsyncLocal<PublicCardSelection?> Scope = new();
    private static readonly AsyncLocal<Dictionary<string, object?>?> Source = new();
    private static readonly AsyncLocal<bool?> ChooseScreen = new();
    private static readonly AsyncLocal<bool> Cancelable = new();
    public static PublicCardSelection? Current => Scope.Value;
    public static Dictionary<string, object?>? CurrentSource => Source.Value;
    public static bool? ChooseScreenCanSkip => ChooseScreen.Value;
    public static bool CanCancel => ChooseScreen.Value ?? Cancelable.Value;

    public static IDisposable TrackSource(Dictionary<string, object?> source)
    {
        var scope = new SourceScope(Source.Value);
        Source.Value = source.Count > 0 ? source : null;
        return scope;
    }

    private sealed class SourceScope(Dictionary<string, object?>? previous) : IDisposable
    {
        public void Dispose() => Source.Value = previous;
    }

    public static void Install()
    {
        var harmony = new Harmony("sts2headless.schema11.selection");
        var prefix = new HarmonyMethod(AccessTools.Method(typeof(Schema11Selection), nameof(Enter)));
        var finalizer = new HarmonyMethod(AccessTools.Method(typeof(Schema11Selection), nameof(Exit)));
        harmony.Patch(AccessTools.Method(typeof(CardSelectCmd), nameof(CardSelectCmd.FromChooseACardScreen)),
            prefix: new HarmonyMethod(AccessTools.Method(typeof(Schema11Selection), nameof(EnterChooseScreen))),
            finalizer: new HarmonyMethod(AccessTools.Method(typeof(Schema11Selection), nameof(ExitChooseScreen))));
        foreach (var method in typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static))
        {
            if (method.Name is "FromDeckForUpgrade" or "FromHandForUpgrade" or "FromDeckForRemoval"
                or "FromDeckForTransformation" or "FromDeckForEnchantment" or "FromHandForDiscard"
                or "FromHand" or "FromDeckGeneric" or "FromSimpleGrid" or "FromSimpleGridForRewards"
                or "FromCombatPile")
            {
                harmony.Patch(method, prefix: prefix, finalizer: finalizer);
            }
        }
    }

    private static void EnterChooseScreen(bool canSkip, out bool? __state)
    {
        __state = ChooseScreen.Value;
        ChooseScreen.Value = canSkip;
    }

    private static void ExitChooseScreen(bool? __state)
    {
        ChooseScreen.Value = __state;
    }

    private static void Enter(MethodBase __originalMethod, object[] __args,
        out (PublicCardSelection? selection, bool cancelable) __state)
    {
        __state = (Scope.Value, Cancelable.Value);
        var prefs = __args.OfType<CardSelectorPrefs>().FirstOrDefault();
        Cancelable.Value = prefs.Cancelable;
        var prompt = (prefs.Prompt?.LocTable, prefs.Prompt?.LocEntryKey);
        var kind = __originalMethod.Name switch
        {
            "FromDeckForUpgrade" or "FromHandForUpgrade" => "smith",
            "FromDeckForRemoval" => "remove",
            "FromDeckForTransformation" => "transform",
            "FromDeckForEnchantment" => "enchant",
            "FromHandForDiscard" => "discard",
            "FromHand" when __args.OfType<CardModel>().Any(card => card.Id.Entry == "SNAP") => "retain",
            _ => prompt switch
            {
                ("card_selection", "TO_TRANSFORM") => "transform",
                ("card_selection", "TO_DISCARD") => "discard",
                ("card_selection", "TO_ENCHANT") => "enchant",
                ("relics", "DOLLYS_MIRROR.selectionScreenPrompt") => "duplicate",
                ("cards", "DUAL_WIELD.selectionScreenPrompt" or "HEIRLOOM_HAMMER.selectionScreenPrompt")
                    => "duplicate",
                ("cards", "GUARDS.selectionScreenPrompt") => "transform",
                _ => null,
            },
        };
        if (kind == "enchant" && __args.OfType<EnchantmentModel>().FirstOrDefault() is { } enchantment)
            Scope.Value = new(kind, enchantment.Id.ToString(), __args.OfType<int>().Single());
        else if (kind != null && kind != __state.selection?.Kind)
            Scope.Value = new(kind);
    }

    private static void Exit((PublicCardSelection? selection, bool cancelable) __state)
    {
        Scope.Value = __state.selection;
        Cancelable.Value = __state.cancelable;
    }
}
