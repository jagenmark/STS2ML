// ARCH-15. Only the fingerprinted sequencing bundle and isolated tests include this helper.
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;

namespace Sts2Headless;

public partial class RunSimulator
{
    // Keep local discounts and normal combat hooks. Exclude only the matching
    // limited waiver in the late pass. Never edit a power or execute a play.
    private static int? WithoutFree(CardModel card, ICombatState state)
    {
        if (card.EnergyCost.CostsX) return null;
        decimal value = card.EnergyCost.GetWithModifiers(CostModifiers.Local);
        if (value < 0) return null;
        foreach (var model in state.IterateHookListeners())
            model.TryModifyEnergyCostInCombat(card, value, out value);
        foreach (var model in state.IterateHookListeners())
        {
            if (model is FreeSkillPower && card.Type == CardType.Skill ||
                model is FreeAttackPower && card.Type == CardType.Attack ||
                model is FreePowerPower && card.Type == CardType.Power) continue;
            model.TryModifyEnergyCostInCombatLate(card, value, out value);
        }
        return Math.Max(0, (int)value);
    }

    private static void AddSequencePreview(CardModel card, Dictionary<string, object?> row,
        IReadOnlyList<Creature> enemies)
    {
        if (row["can_play"] is not true || card.CombatState is not { } state ||
            CombatManager.Instance.ShouldSkipCombatEffect) return;
        var data = new Dictionary<string, object?>();
        if (WithoutFree(card, state) is int cost) data["cost_without_free"] = cost;
        int Plays(Creature? target) => Hook.ModifyCardPlayCount(state, card,
            1 + card.GetEnchantedReplayCount(), target, out _);
        if (card.TargetType == TargetType.AnyEnemy)
            data["target_plays"] = enemies.Select((enemy, index) =>
                new { target_index = index, play_count = Plays(enemy) }).ToArray();
        else
            data["play_count"] = Plays(null);
        row["sequence"] = data;
    }
}
