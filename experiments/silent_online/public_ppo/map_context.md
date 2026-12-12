# Public map context experiment

Set `PUBLIC_MAP_CONTEXT=1` for an isolated Schema 13 rollout. The default rollout is
unchanged. Use the same switch for training and evaluation. The existing weights
receive new inputs immediately, so this is not a function-preserving conversion.

The adapter reuses the public map response on map choices. Other noncombat
prompts (including rewards, shops, camps, events, card selections and bundles)
request the current public layout. We use legal destinations at map time and
the current node's printed outgoing edges elsewhere. Travel modifiers can
change actual legal destinations. Row zero represents the initial Ancient,
whose edges are omitted by the host. A missing current node or exhausted
route yields no new observations. Nested combat prompts keep their native rows.

Each destination gains two independent `map_route` tokens. Matching map
actions also get these two records as children. The original observation,
action order, references, priors and history retain their values. The new
records reuse typed fields in the current wire format.

- `index` 0 and 1 mark the lower and upper bounds. The `room_Monster`,
  `room_Unknown`, `room_Shop` and `room_RestSite` fields count rooms from
  the destination through the room immediately before the first elite.
  Bounds are independent and may be attained on different routes.
- If an elite is reachable, only paths that encounter one contribute to
  these bounds and to `distance_elite`. If all paths avoid elites, bounds
  extend to the boss and the elite distance is absent.
- `paths_to_boss`, min/max elite counts, and nearest shop/rest distances
  use all complete paths. Distances are row offsets from the destination.
  Unknown rooms keep their displayed type. No seed or hidden outcome is used.

### Joint options

Set `PUBLIC_ROUTE_OPTIONS=1` together with `PUBLIC_MAP_CONTEXT=1` to distinguish
facilities on the same path from mutually exclusive alternatives. When more
than one combination is possible, each feasible combination gets one record
with `index=2`, binary shop/rest presence and the minimum number of visible
Monster rooms required for that exact combination. The horizon is identical
to the two bound records. A memoized pass keeps at most four costs per node.
The minimum is attainable on a printed path. Unknown rooms, travel relics
and decisions made en route can still change the realized cost.

In 340 archived map menus (524 destinations), 241 destinations offered
multiple combinations. Of those, 148 allowed both facilities individually.
Seven required choosing between them and 56 required more Monster rooms
to get both than the overall minimum. These counts include repeated maps.
They quantify ambiguity in the summaries, without establishing an effect
on the policy or win rate.

## Verification

From the repository root with the v0.114 host installed:

```powershell
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema13-v114-parity4-ram").Path
py -3.14 -m pytest experiments/silent_online/public_ppo/test_map_context.py -q
```

In the v16916 CPU input archive, swapping the visible room types at (2,6)
and (8,6) left the original board and candidates byte-identical. With the
switch enabled, both changed. The range of monster rooms before the first
elite on the (1,6) branch shifted from 2–8 to 3–9. Across 44 archived map
decisions and 63 candidates, the largest absolute difference between native
and NumPy logits was 0.000033. Additional encoding took about 0.43 ms per map
decision in this sample, excluding map RPCs. The smoke test also used the
real CPU host with the opening event and first map choice. These checks cover
visibility and encoding. Win rate and end-to-end throughput require a separate
paired evaluation.
