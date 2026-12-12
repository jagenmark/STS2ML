# CPU check against the v0.114 combat engine

Run from the repository root in an isolated shell.

```powershell
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema13-v114-parity4-ram").Path
$env:DOTNET_TieredCompilation = "0"
py -3.14 experiments/silent_online/public_ppo/check_hand_damage_host.py
```

One disposable host resets between cases. Each fixture supplies a deck and
an encounter, then the estimator reads only the visible opening board. The
checker executes its proposed sequence through the normal legal menu,
remapping the original hand positions after each card. It checks direct HP
first and ends the turn for a predicted poison tick on a surviving target.
These fixtures avoid regeneration and other competing turn-boundary HP effects.

The parity4-ram run matched direct and final HP in all nine checks. The
three positive lethal predictions all killed their targets, including the
Leaf Slime that survived two Poisoned Stabs at 3 HP and died to poison.

| Target | Initial HP | After cards | After predicted poison |
|---|---:|---:|---:|
| Shrinker Beetle | 41 | 23 | — |
| Seapunk | 48 | 18 | — |
| Bowlbug Egg | 24 | 0 | — |
| Leaf Slime S | 15 | 3 | 0 |
| Twig Slime M | 29 | 11 | 2 |
| Twig Slime S | 12 | 0 | — |
| Thieving Hopper | 84 | 48 | — |
| Nibbit | 47 | 47 | 32 |
| Mawler | 76 | 54 | — |

These are targeted regression cases with controlled hands, including repeated
copies, zero-cost cards, area damage and mixed costs. Two checks intentionally
use different targets on the same initial Slimes board. This sample cannot
estimate population error, prove optimality of the recommended sequence,
or validate later fights with reactive relics, dynamic costs and draw effects.
