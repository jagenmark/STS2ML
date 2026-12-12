using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;

namespace Sts2Headless;

// Only built into the isolated potion experiment. The menu reuses the event
// wire, with no event ID/name, so it cannot change the event history.
public partial class RunSimulator
{
    private static readonly bool PotionChoices =
        Environment.GetEnvironmentVariable("PUBLIC_POTION_CHOICES") == "1"
        && Environment.GetEnvironmentVariable("PUBLIC_MODEL_SCHEMA") == "13";
    private readonly Queue<PotionReward> _potionOffers = new();

    private static bool CanSwap(Player player, PotionReward reward) =>
        !player.HasOpenPotionSlots && reward.Potion is { } offered &&
        player.Potions.Any(p => CanDiscardPotion(player, p)) &&
        Hook.ShouldProcurePotion(player.RunState, player.Creature.CombatState, offered, player);

    private Dictionary<string, object?> PotionMenu(Player player)
    {
        var reward = _potionOffers.Peek();
        var offered = reward.Potion!;
        // The keep action identifies the offered potion that would be passed
        // up. Each swap identifies exactly the owned potion that would be lost.
        var options = new List<Dictionary<string, object?>>
        {
            new() {
                ["index"] = 0, ["option_id"] = "POTION_KEEP",
                ["title"] = $"Keep current potions, skip {offered.Id.Entry}",
                ["id"] = offered.Id.ToString(),
            },
        };
        var index = 0;
        foreach (var potion in player.PotionSlots)
        {
            if (potion != null && CanDiscardPotion(player, potion))
                options.Add(new() {
                    ["index"] = index + 1, ["option_id"] = "POTION_REPLACE",
                    ["title"] = $"Replace {potion.Id.Entry} with {offered.Id.Entry}",
                    ["physical_slot"] = index, ["id"] = potion.Id.ToString(),
                });
            index++;
        }
        var result = new Dictionary<string, object?> {
            ["type"] = "decision", ["decision"] = "event_choice",
            ["context"] = RunContext(), ["options"] = options, ["player"] = PlayerSummary(player),
        };
        if (_runState!.CurrentRoom is CombatRoom { RoomType: RoomType.Boss } && IsAct3FirstBoss())
            result["act3_boss1_cleared"] = true;
        return result;
    }

    private Dictionary<string, object?> ResolvePotionMenu(Player player, int option)
    {
        var reward = _potionOffers.Peek();
        if (option == 0)
            reward.OnSkipped();
        else
        {
            var old = option > 0 ? player.PotionSlots.ElementAtOrDefault(option - 1) : null;
            if (old == null || !CanDiscardPotion(player, old) || !CanSwap(player, reward))
                return Error("Potion swap unavailable");
            PotionCmd.Discard(old).GetAwaiter().GetResult();
            if (!reward.SelectUnsynchronized().GetAwaiter().GetResult()
                || !player.Potions.Contains(reward.Potion!))
                return Error("Potion reward could not be collected after discard");
        }
        _potionOffers.Dequeue();
        _syncCtx.Pump();
        WaitForActionExecutor();
        return DetectDecisionPoint();
    }
}
