# Event inputs under the v29600 contract

An isolated CPU fixture used the combat-v2 host with perf06-sequence-v1, seed EVENT-AUDIT-1 and a fresh reset per event. Set 63 HP, 180 gold, Strike, Dash, Noxious Fumes, Leg Sweep, Defend, Molten Egg, Meat Cleaver, Energy Potion and Flex Potion before entering each room. This probes the input contract without evaluating weights or reconstructing historical states.

The [public rows](../../experiments/silent_online/public_ppo/schema14_public.py) and [action references](../../experiments/silent_online/public_ppo/schema14_actions.py) matched between Python and compiled projection. The configured opt4-mode and reference Encoder batches matched array for array with the 25,827-term vocabulary on three event menus and two subsequent enchant menus, without map history. Each choose_option referenced one option row. Each sibling carried the same event variables alongside a distinct initial_option. The actor receives IDs and numeric features, without localized rules prose.

- Sapphire Seed had EAT and PLANT, both with Heal 9 and SOWN.title. No effective healing cap or upgrade versus enchant target comparison was supplied. PLANT exposed ENCHANTMENT.SOWN, amount 1 and five selectable cards.
- Wood Carvings had BIRD, SNAKE and TORUS, each with PECK.title, SLITHER.title and TORIC_TOUGHNESS.title. No cost distribution or transformed card stat preview was supplied. SNAKE exposed ENCHANTMENT.SLITHER, amount 1 and the same five selectable cards.
- Ranwid had POTION, GOLD and RELIC with 100 gold, FLEX_POTION.title and MOLTEN_EGG.title in every option. RELIC removed Molten Egg and granted Oddly Smooth Stone and Festive Popper. A separate starter-only fixture without potions had locked item options with generic placeholders. Display labels alone cannot diagnose missing identity.

The deck was available before selection, including cost 2 on Dash and Leg Sweep, Power on Noxious Fumes, current stats and upgrade previews. The results establish availability, not learned use or optimality.
