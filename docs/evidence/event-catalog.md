# Event catalog for Silent A10, v0.114

Each row names the main decision and what a public option representation should preserve. Families are design groupings, not game tags. Some events span more than one family. See the [audit](../archive/schema14/event-audit.md), [menu counts and field gaps](event-audit.csv) and [observed choices](event-options.csv). Special routes and Ancients have separate coverage. This is a decision map, not an executable rules engine.

| Event ID | Family | Trade-offs and follow-up decisions |
| --- | --- | --- |
| ABYSSAL_BATHS | Sequence | Heal or exchange damage for max HP. Track repeated baths, current damage and the exit. |
| AMALGAMATOR | Deck | Trade two Strikes or two Defends for the corresponding merged card. Count eligible copies and lost upgrades. |
| AROMA_OF_CHAOS | Deck | Transform or upgrade a chosen card. Compare eligible targets and upgrade previews. |
| BATTLEWORN_DUMMY | Combat | Choose a dummy HP tier for a potion, two random upgrades or a relic. Bind HP and prize to each tier. |
| BRAIN_LEECH | Resources | Pay HP for a colorless reward or draft from random cards. Keep selection counts separate from cards forced into the deck. |
| BUGSLAYER | Deck | Choose one of two named cards. Bind the exact card to its option. |
| BYRDONIS_NEST | Sequence | Eat the egg for max HP or carry it to hatch at a rest site. Track the future campfire action. |
| COLORFUL_PHILOSOPHERS | Deck | Take cards from another character pool or Prismatic Shard. Preserve pool, quantity and persistent effect. |
| COLOSSAL_FLOWER | Sequence | Take the current gold or spend escalating HP to go deeper, eventually reaching Pollinous Core. Recompute each page. |
| CRYSTAL_SPHERE | Special | Pay gold or take Debt for different numbers of divinations. Audit the minigame separately. |
| DENSE_VEGETATION | Combat | Heal then fight or lose HP for gold. Preserve outcome order. |
| DOLL_ROOM | Sequence | Random doll for free or pay HP to choose among two or three dolls. Distinguish menu size and actual follow-up offers. |
| DOORS_OF_LIGHT_AND_DARK | Deck | Remove or upgrade a card. Expose both target sets and the best available upgrades. |
| DROWNING_BEACON | Trade | Bottle a potion or lose max HP for a relic. Include belt space, item identity and max HP loss. |
| ENDLESS_CONVEYOR | Sequence | Leave, observe or buy the current dish. HP, gold, card, upgrade, transform and potion effects vary by dish. Refresh after each purchase. |
| FAKE_MERCHANT | Special | A counterfeit shop, not a standard event menu. Check fake item identities, price, Foul Potion and shop exit via the shop path. |
| FIELD_OF_MAN_SIZED_HOLES | Deck | Enchant with Perfect Fit or remove cards and take Normality. Bind the curse and eligible removals. |
| GRAVE_OF_THE_FORGOTTEN | Deck | Accept the relic or take Decay for an enchant on an exhausting card. Preserve the target restriction. |
| HUNGRY_FOR_MUSHROOMS | Trade | Big Mushroom gives max HP but reduces opening draw. Fragrant Mushroom costs HP and upgrades random cards. Preserve both sides of each relic. |
| INFESTED_AUTOMATON | Deck | Random Power or zero-cost card. Represent the pool constraint without predicting the draw. |
| JUNGLE_MAZE_ADVENTURE | Resources | Take gold together or pay HP for the solo payout. Compare net gold difference with HP cost. |
| LOST_WISP | Trade | Gold or a relic plus curse. Preserve both item identities. |
| LUMINOUS_CHOIR | Deck | Buy a random relic or remove two cards and take Spore Mind. Count removals and curse cost. |
| MORPHIC_GROVE | Deck | Gain max HP or lose all current gold to transform two cards. Require 100 gold and two transformable cards for normal entry. |
| MUSEUM_OF_TORTURE | Sequence | After forced pages, take the displayed relic and a random curse or escape at a max HP cost. Keep page identity. |
| POTION_COURIER | Trade | Several Foul Potions or a random uncommon potion. Track open slots and possible merchant use. |
| PUNCH_OFF | Combat | Fight for rewards or take Injury and a random relic. Include current survivability and the guaranteed curse. |
| RANWID_THE_ELDER | Trade | Give the offered potion or 100 gold for one random relic, or the offered relic for two. Require Act 2+, potion, tradable relic and 100 gold. |
| REFLECTIONS | Deck | Duplicate the deck with Bad Luck or downgrade two and upgrade four random cards. Count applicable targets. |
| RELIC_TRADER | Trade | Bind each top, middle or bottom owned relic to its own replacement. One trade ends the event. |
| ROOM_FULL_OF_CHEESE | Deck | Select two of eight common cards or lose HP for Chosen Cheese. Keep choice count and pool. |
| ROUND_TEA_PARTY | Sequence | Take the tea relic and fully heal or lose HP for a random relic. Track continuation and actual healing. |
| SAPPHIRE_SEED | Deck | Heal up to 9 and upgrade, or grant Sown for energy on first play each combat. Show both target sets and missing HP. |
| SELF_HELP_BOOK | Deck | Pick an Attack, Skill or Power enchantment. Bind the matching effect, amount and eligible card class. |
| SHRINE_OF_THE_WARLORD | Trade | Take the weapon or shield card, or take Wings with Clumsy. Distinguish card from relic and curse. |
| SLIPPERY_BRIDGE | Sequence | Remove the displayed card or pay HP to reroll it. Preserve card upgrades, price and the stop action. |
| SPIRALING_WHIRLPOOL | Deck | Heal, apply Spiral to a basic Strike or Defend, or take a random relic with Writhe. |
| SPIRIT_GRAFTER | Resources | Heal and add Metamorphosis or pay HP for a chosen upgrade. Cap healing at missing HP. |
| STONE_OF_ALL_TIME | Trade | Lose the displayed potion for max HP or pay HP for Vigorous on an Attack. Bind the item and enchant amount. |
| SUNKEN_STATUE | Trade | Trade HP for gold or take the named relic. Compare health buffer and inventory. |
| SUNKEN_TREASURY | Resources | Take the small gold payout or accept Greed for the large payout. Encode incremental gold and curse. |
| SYMBIOTE | Deck | Enchant an Attack with Corrupted or transform a card. Expose the different target sets. |
| TABLET_OF_TRUTH | Sequence | Heal or spend max HP reading for random or deck-wide upgrades. Track current page and exit. |
| TEA_MASTER | Trade | Buy Bone Tea or Ember Tea or take Tea of Discourtesy. Bind price and time-limited effects including drawbacks. |
| THERMAE_NONUPEIPE | Trade | Pay for Bath Towel, spend all gold on Bath Robes or take HP loss and Guilty cards for the drink relic. |
| THE_ARCHITECT | Special | Terminal dialogue and victory progression. Exclude forced navigation from strategic metrics. |
| THE_FUTURE_OF_POTIONS | Identity | Give one displayed potion for a three-card upgraded reward. Bind the actual slot, potion, resulting rarity and displayed card type before scoring. |
| THE_LANTERN_KEY | Combat | Return the key for gold or fight for the key. Track the linked War Historian opportunity. |
| THE_LEGENDS_WERE_TRUE | Trade | Take Spoils Map or lose HP for a random potion. Include remaining map and belt capacity. |
| THIS_OR_THAT | Resources | Curse for a random relic or HP for gold. Preserve exact curse and resource deltas. |
| TINKER_TIME | Sequence | Build a card through type and effect choices. Persist earlier components and current numbers between pages. |
| TRASH_HEAP | Trade | Pay HP for a random forgotten relic or receive gold and a random forgotten card. Preserve the special pools. |
| TRIAL | Sequence | Accept or resist the role, then resolve staged verdicts. Bind each page to its own curse, relics, upgrades, healing, gold, rewards or transforms. |
| UNREST_SITE | Resources | Lose max HP for a random relic or heal fully and receive Poor Sleep. Keep current HP and lasting cost separate. |
| WAR_HISTORIAN_REPY | Special | Lantern Key follow-up. Spend key for History Course or two potions and two relics. Handle extra unlocks separately from normal random entry. |
| WATERFALL_OF_OBVIOUS_SECRETS | Sequence | After entering, take a relic plus Guilty cards, Dingy Dagger, or pay gold for a random rare card. |
| WATERLOGGED_SCRIPTORIUM | Deck | Gain 6 max HP or pay for Steady on one or multiple cards. Bind Retain, cost and legal target count. |
| WELCOME_TO_WONGOS | Sequence | Buy a common, featured or delayed mystery reward, or leave with a random downgrade. Track price, delay and points. |
| WELLSPRING | Deck | Remove a card and receive Guilty cards or take a random potion. Include curse count and belt capacity. |
| WHISPERING_HOLLOW | Resources | Pay gold for two potions or HP to transform one card. Check slots and transform targets. |
| WOOD_CARVINGS | Deck | Transform a starter into Peck or Toric Toughness, or grant Slither. Expose eligible costs and the 0–3 reroll rule, including downside. |
| WUPPY_IN_TROUBLE | Trade | Pay HP for lower-HP Wuppy, take Injury for higher-HP Wuppy or ignore for a potion. Separate player HP and pet HP. |
| ZEN_WEAVER | Deck | Pay different prices for one removal, two removals or Enlightenment. Bind price and target count to each option. |
| DARV | Ancient | Boss relics including Snecko Eye and Runic Pyramid. Preserve energy, draw and restrictions. |
| NEOW | Ancient | Starting bonuses including Precise Scissors and Lost Coffer. Bind each visible gift, drawback and follow-up. |
| NONUPEIPE | Ancient | Gifts including Beautiful Bracelet and Diamond Diadem. Link the offered relic to its persistent effects. |
| OROBAS | Ancient | Gifts including Glass Eye and Touch of Orobas. Distinguish immediate changes from future triggers. |
| PAEL | Ancient | Body-part gifts including Claw and Eye. Preserve each distinct relic and trigger. |
| TANX | Ancient | Weapon gifts including Crossbow and Meat Cleaver. Link weapon effects to relevant cards. |
| TEZCATARA | Ancient | Gifts including Toy Box and Seal of Gold. Retain the visible underlying item when a wrapper is present. |
| VAKUU | Ancient | Gifts including Fiddle and Jeweled Mask. Preserve attached conditions and downsides. |
