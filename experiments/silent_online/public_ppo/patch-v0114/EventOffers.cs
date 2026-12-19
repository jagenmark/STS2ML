// Public, non-mutating v0.114 decision data. Never generate a reward or inspect an RNG.
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Enchantments;

namespace Sts2Headless;

public partial class RunSimulator
{
    private static object PublicOffer(Player player, EventOption option, int index, EventModel model)
    {
        var id = model.Id.Entry;
        if (id == "SLIPPERY_BRIDGE" && option.TextKey?.EndsWith(".OVERCOME") == true)
        {
            // The button already displays this card's title and hover tip.
            var card = model.GetType().GetProperty("RandomCardToLose",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                ?.GetValue(model) as CardModel;
            if (card == null) throw new InvalidOperationException("Missing bridge card");
            return new { card = card.Id.Entry, upgrades = card.CurrentUpgradeLevel };
        }
        if (id == "THE_FUTURE_OF_POTIONS" && option.TextKey?.EndsWith(".POTION") == true)
        {
            // GenerateInitialOptions enumerates occupied belt slots, up to three.
            var slot = Enumerable.Range(0, player.PotionSlots.Count)
                .Where(i => player.PotionSlots[i] != null).ElementAt(index);
            var potion = player.PotionSlots[slot]!;
            var vars = option.Description!.Variables;
            if (!Equals(vars["Potion"], potion.Title.GetFormattedText()))
                throw new InvalidOperationException("Potion offer mismatch");
            return new { slot, potion = potion.Id.Entry, rarity = vars["Rarity"], type = vars["Type"] };
        }
        if (id == "MUSEUM_OF_TORTURE" && option.TextKey?.EndsWith(".TAKE") == true)
            return new { display = option.Description!.Variables["Relic"] };
        return new { relic = option.Relic?.Id.Entry };
    }

    private static object[] PublicTargets(Player player, string id)
    {
        return player.Deck.Cards.Select(c =>
        {
            var tags = new List<string>();
            if (c.IsRemovable) tags.Add("remove");
            if (c.IsUpgradable) tags.Add("upgrade");
            if (c.IsUpgraded) tags.Add("downgrade");
            if (c.IsTransformable) tags.Add("transform");
            if (c.Rarity == CardRarity.Basic)
            {
                if (c.IsTransformable) tags.Add("starter");
                if (c.IsRemovable && c.Tags.Contains(CardTag.Strike)) tags.Add("strike");
                if (c.IsRemovable && c.Tags.Contains(CardTag.Defend)) tags.Add("defend");
            }
            void Check<T>(string name) where T : EnchantmentModel
            {
                if (ModelDb.Enchantment<T>().CanEnchant(c)) tags.Add(name);
            }
            switch (id)
            {
                case "SAPPHIRE_SEED": Check<Sown>("SOWN"); break;
                case "WOOD_CARVINGS": Check<Slither>("SLITHER"); break;
                case "SYMBIOTE": Check<Corrupted>("CORRUPTED"); break;
                case "SPIRALING_WHIRLPOOL": Check<Spiral>("SPIRAL"); break;
                case "GRAVE_OF_THE_FORGOTTEN": Check<SoulsPower>("SOULS_POWER"); break;
                case "FIELD_OF_MAN_SIZED_HOLES": Check<PerfectFit>("PERFECT_FIT"); break;
                case "STONE_OF_ALL_TIME": Check<Vigorous>("VIGOROUS"); break;
                case "WATERLOGGED_SCRIPTORIUM": Check<Steady>("STEADY"); break;
                case "NONUPEIPE": Check<Swift>("SWIFT"); break;
                case "OROBAS": Check<Imbued>("IMBUED"); break;
                case "PAEL": Check<Goopy>("GOOPY"); Check<Clone>("CLONE"); break;
                case "TANX": Check<Instinct>("INSTINCT"); break;
                case "TEZCATARA":
                    if (c.Rarity == CardRarity.Basic && c.Tags.Contains(CardTag.Strike))
                        Check<TezcatarasEmber>("TEZCATARAS_EMBER");
                    break;
                case "SELF_HELP_BOOK":
                    if (c.Type == CardType.Attack) Check<Sharp>("SHARP");
                    if (c.Type == CardType.Skill) Check<Nimble>("NIMBLE");
                    if (c.Type == CardType.Power) Check<Swift>("SWIFT");
                    break;
            }
            return (object)new { tags, type = c.Type.ToString(), cost = c.EnergyCost.CostsX ? -1 :
                c.EnergyCost.GetWithModifiers(CostModifiers.Local), upgraded = c.IsUpgraded,
                enchanted = c.Enchantment != null };
        }).ToArray();
    }
}
