# CROSS-01 results

Read each arm as macro then combat. 0 is v0, R is v512 raw and E is v512 EMA. All arms played the same 192 seeds. See [methods and incident review](README.md).

## Conditional act conversions

| Arm | Act 2 | Act 3 | Wins | Win % | Clear 1 % | Clear 2 % | Clear 3 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | 159 | 144 | 104 | 54.167 | 82.812 | 90.566 | 72.222 |
| 0R | 156 | 135 | 84 | 43.75 | 81.25 | 86.538 | 62.222 |
| R0 | 168 | 146 | 84 | 43.75 | 87.5 | 86.905 | 57.534 |
| RR | 158 | 141 | 69 | 35.938 | 82.292 | 89.241 | 48.936 |
| 0E | 161 | 148 | 103 | 53.646 | 83.854 | 91.925 | 69.595 |
| E0 | 162 | 142 | 95 | 49.479 | 84.375 | 87.654 | 66.901 |
| EE | 166 | 152 | 93 | 48.438 | 86.458 | 91.566 | 61.184 |

## Factorial estimates in percentage points

| Version | Effect | Estimate [95% CI] |
| --- | ---: | ---: |
| R | macro | -9.11 [-15.36, -2.86] |
| R | combat | -9.11 [-14.06, -4.17] |
| R | interaction | +2.60 [-7.29, +12.50] |
| E | macro | -4.95 [-10.16, +0.26] |
| E | combat | -0.78 [-5.73, +3.91] |
| E | interaction | -0.52 [-9.38, +8.33] |

## Paired win differences in percentage points

| Arm | Reference | Difference [95% CI] | Gains | Losses | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0R | 00 | -10.42 [-17.19, -3.65] | 14 | 34 | 0.0055152 |
| R0 | 00 | -10.42 [-18.23, -2.60] | 19 | 39 | 0.011928 |
| RR | 00 | -18.23 [-26.04, -10.42] | 16 | 51 | 2.169e-05 |
| 0E | 00 | -0.52 [-6.77, +5.73] | 18 | 19 | 1 |
| E0 | 00 | -4.69 [-11.98, +2.60] | 21 | 30 | 0.26244 |
| EE | 00 | -5.73 [-13.02, +1.56] | 20 | 31 | 0.16078 |
| R0 | 0R | +0.00 [-7.81, +7.81] | 29 | 29 | 1 |
| RR | 0R | -7.81 [-15.62, +0.00] | 24 | 39 | 0.076926 |
| 0E | 0R | +9.90 [+2.60, +17.19] | 35 | 16 | 0.010974 |
| E0 | 0R | +5.73 [-2.08, +13.54] | 37 | 26 | 0.20737 |
| EE | 0R | +4.69 [-2.60, +12.50] | 32 | 23 | 0.28061 |
| RR | R0 | -7.81 [-14.58, -1.04] | 16 | 31 | 0.039986 |
| 0E | R0 | +9.90 [+2.08, +17.71] | 41 | 22 | 0.022575 |
| E0 | R0 | +5.73 [-2.08, +13.54] | 34 | 23 | 0.18485 |
| EE | R0 | +4.69 [-2.60, +11.98] | 32 | 23 | 0.28061 |
| 0E | RR | +17.71 [+9.90, +25.52] | 50 | 16 | 3.328e-05 |
| E0 | RR | +13.54 [+5.73, +21.35] | 46 | 20 | 0.0018582 |
| EE | RR | +12.50 [+4.69, +20.31] | 43 | 19 | 0.0031561 |
| E0 | 0E | -4.17 [-10.94, +3.12] | 20 | 28 | 0.31233 |
| EE | 0E | -5.21 [-11.46, +1.04] | 15 | 25 | 0.15386 |
| EE | E0 | -1.04 [-7.81, +5.73] | 22 | 24 | 0.883 |

## Act 2 entry means

| Arm | HP | Max HP | HP % | Gold | Deck | Upgraded | Relics | Potions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | 28.23 | 73.94 | 38.19 | 225.43 | 20.19 | 3.38 | 5.85 | 1.37 |
| 0R | 29.53 | 74.11 | 39.77 | 224.98 | 20.10 | 3.32 | 5.78 | 1.06 |
| R0 | 32.94 | 74.21 | 44.30 | 184.48 | 18.94 | 2.76 | 5.36 | 1.31 |
| RR | 34.45 | 74.19 | 46.56 | 182.40 | 18.98 | 2.80 | 5.38 | 1.04 |
| 0E | 29.70 | 73.80 | 40.27 | 223.56 | 20.09 | 3.33 | 5.86 | 1.14 |
| E0 | 30.54 | 74.12 | 41.19 | 209.92 | 19.65 | 3.02 | 5.75 | 1.38 |
| EE | 32.42 | 74.02 | 43.83 | 210.99 | 19.60 | 3.13 | 5.74 | 1.12 |

## Act 3 entry means

| Arm | HP | Max HP | HP % | Gold | Deck | Upgraded | Relics | Potions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | 39.15 | 75.66 | 51.74 | 230.49 | 24.25 | 7.10 | 11.17 | 1.67 |
| 0R | 38.75 | 75.79 | 51.36 | 213.34 | 24.25 | 7.14 | 11.13 | 1.47 |
| R0 | 40.27 | 76.59 | 52.49 | 200.06 | 22.38 | 6.16 | 10.21 | 1.74 |
| RR | 39.99 | 76.97 | 51.91 | 205.25 | 22.48 | 6.25 | 9.94 | 1.47 |
| 0E | 41.41 | 75.84 | 54.69 | 229.99 | 24.14 | 7.03 | 11.10 | 1.47 |
| E0 | 40.00 | 75.25 | 53.25 | 207.80 | 23.49 | 6.74 | 10.77 | 1.68 |
| EE | 40.47 | 76.23 | 53.45 | 210.70 | 23.41 | 6.82 | 10.78 | 1.51 |

## Elite encounters by act and rest choices

| Arm | Act 1 | Act 2 | Act 3 | Elites/run | Rest decisions | Smith % | Heal % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | 361 | 295 | 255 | 4.745 | 1635 | 56.391 | 40.917 |
| 0R | 355 | 276 | 234 | 4.505 | 1584 | 54.798 | 42.551 |
| R0 | 237 | 199 | 144 | 3.021 | 1663 | 46.302 | 48.888 |
| RR | 232 | 174 | 145 | 2.87 | 1584 | 47.033 | 48.169 |
| 0E | 360 | 302 | 249 | 4.745 | 1667 | 56.569 | 40.492 |
| E0 | 327 | 261 | 198 | 4.094 | 1663 | 51.894 | 44.799 |
| EE | 325 | 275 | 219 | 4.266 | 1705 | 52.61 | 44.106 |

## Card rewards

| Arm | Decisions | Taken | Alternatives | Skipped | Skip % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00 | 3318 | 2216 | 16 | 1086 | 32.731 |
| 0R | 3225 | 2149 | 15 | 1061 | 32.899 |
| R0 | 3258 | 1957 | 18 | 1283 | 39.38 |
| RR | 3125 | 1886 | 8 | 1231 | 39.392 |
| 0E | 3346 | 2223 | 13 | 1110 | 33.174 |
| E0 | 3299 | 2057 | 10 | 1232 | 37.345 |
| EE | 3391 | 2079 | 10 | 1302 | 38.396 |

## Deaths by room

| Arm | Caps | Normal | Elite | Act 1-2 bosses | Act 3 first | Act 3 second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | 0 | 4 | 22 | 24 | 12 | 26 |
| 0R | 1 | 5 | 30 | 23 | 17 | 32 |
| R0 | 0 | 11 | 16 | 24 | 18 | 39 |
| RR | 0 | 16 | 22 | 22 | 17 | 46 |
| 0E | 0 | 2 | 25 | 21 | 13 | 28 |
| E0 | 0 | 8 | 19 | 26 | 18 | 26 |
| EE | 0 | 7 | 18 | 21 | 19 | 34 |

## Act 1 deaths / encounters with at least one death

| Room | ID or opening roster | 00 | 0R | R0 | RR | 0E | E0 | EE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boss | Ceremonial Beast Boss | 3/31 | 3/29 | 2/32 | 4/31 | 4/32 | 4/32 | 3/33 |
| Boss | Lagavulin Matriarch Boss | 3/33 | 4/36 | 1/36 | 4/34 | 4/36 | 1/35 | 2/35 |
| Boss | Soul Fysh Boss | 3/29 | 2/29 | 1/29 | 2/29 | 2/28 | 1/29 | 2/28 |
| Boss | The Kin Boss | 3/21 | 3/19 | 4/20 | 4/21 | 3/22 | 6/22 | 5/22 |
| Boss | Vantom Boss | 1/34 | 0/31 | 2/35 | 0/33 | 1/32 | 2/34 | 1/36 |
| Boss | Waterfall Giant Boss | 1/25 | 2/26 | 1/27 | 2/26 | 2/27 | 1/25 | 1/26 |
| Elite | Bygone Effigy | 3/53 | 5/53 | 3/34 | 2/33 | 3/53 | 2/51 | 2/50 |
| Elite | Byrdonis | 0/52 | 0/50 | 1/38 | 1/36 | 0/53 | 1/49 | 0/48 |
| Elite | Phantasmal Gardener + Phantasmal Gardener + Phantasmal Gardener + Phantasmal Gardener | 5/61 | 2/60 | 0/40 | 3/41 | 2/61 | 2/54 | 3/57 |
| Elite | Phrog Parasite | 7/62 | 11/57 | 5/36 | 6/36 | 8/60 | 5/50 | 3/50 |
| Elite | Skulking Colony | 1/64 | 0/67 | 1/47 | 0/45 | 0/66 | 1/61 | 0/60 |
| Elite | Terror Eel | 1/69 | 0/68 | 0/42 | 1/41 | 0/67 | 0/62 | 0/60 |
| Monster | Axe Ruby Raider + Crossbow Ruby Raider + Tracker Ruby Raider | 1/1 | 0/0 | 0/2 | 0/1 | 1/1 | 0/0 | 0/0 |
| Monster | Calcified Cultist + Damp Cultist | 0/12 | 1/14 | 1/19 | 0/17 | 0/12 | 2/12 | 0/13 |
| Monster | Cubex Construct | 0/15 | 1/15 | 0/17 | 0/16 | 0/15 | 1/17 | 1/16 |
| Monster | Flyconid + Leaf Slime M | 0/6 | 0/6 | 0/12 | 1/12 | 0/7 | 0/9 | 0/8 |
| Monster | Flyconid + Snapping Jaxfruit | 1/16 | 1/15 | 1/21 | 0/20 | 0/15 | 0/20 | 0/20 |
| Monster | Fossil Stalker | 0/13 | 0/14 | 0/18 | 0/16 | 0/12 | 0/14 | 1/14 |
| Monster | Fuzzy Wurm Crawler + Shrinker Beetle | 0/9 | 0/9 | 0/12 | 1/14 | 0/9 | 1/9 | 1/11 |
| Monster | Leaf Slime M + Leaf Slime S + Twig Slime M + Twig Slime S | 0/15 | 1/14 | 0/14 | 0/15 | 0/14 | 0/15 | 0/15 |
| Monster | Two Tailed Rat + Two Tailed Rat + Two Tailed Rat | 0/15 | 0/16 | 0/20 | 1/19 | 1/17 | 0/17 | 1/17 |
| Monster | Wriggler + Wriggler + Wriggler + Wriggler | 0/7 | 0/6 | 1/12 | 2/11 | 0/6 | 0/6 | 0/6 |

## Act 2 deaths / encounters with at least one death

| Room | ID or opening roster | 00 | 0R | R0 | RR | 0E | E0 | EE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boss | Kaiser Crab Boss | 1/61 | 4/54 | 4/57 | 2/53 | 2/58 | 5/61 | 3/65 |
| Boss | Knowledge Demon Boss | 2/44 | 1/44 | 1/50 | 2/50 | 1/46 | 1/44 | 0/42 |
| Boss | The Insatiable Boss | 7/49 | 4/46 | 8/52 | 2/44 | 2/49 | 5/48 | 4/52 |
| Elite | Decimillipede Segment Back + Decimillipede Segment Front + Decimillipede Segment Middle | 2/105 | 9/104 | 5/71 | 2/59 | 6/103 | 4/90 | 3/96 |
| Elite | Entomancer | 0/92 | 0/83 | 0/57 | 0/53 | 0/97 | 1/79 | 1/81 |
| Elite | Infested Prism | 2/98 | 2/89 | 0/71 | 4/62 | 2/102 | 2/92 | 2/98 |
| Monster | Bowlbug Rock + Bowlbug Silk + Slumbering Beetle | 0/24 | 0/23 | 1/32 | 0/31 | 0/24 | 0/27 | 0/24 |
| Monster | Chomper + Chomper | 0/29 | 0/29 | 0/36 | 1/32 | 0/29 | 0/31 | 0/34 |
| Monster | Exoskeleton + Exoskeleton + Exoskeleton + Exoskeleton | 0/34 | 0/30 | 1/37 | 0/41 | 0/35 | 0/37 | 0/31 |
| Monster | Hunter Killer | 0/39 | 0/39 | 2/45 | 1/44 | 0/35 | 0/41 | 0/42 |
| Monster | Louse Progenitor | 0/32 | 0/26 | 0/38 | 0/34 | 0/32 | 1/36 | 0/38 |
| Monster | Myte + Myte | 1/15 | 1/17 | 0/22 | 1/19 | 0/14 | 0/15 | 0/14 |
| Monster | Ovicopter | 0/31 | 0/34 | 0/41 | 0/36 | 0/31 | 0/37 | 1/34 |
| Monster | Spiny Toad | 0/26 | 0/28 | 0/40 | 1/42 | 0/25 | 0/30 | 0/29 |
| Monster | The Obscura | 0/30 | 0/31 | 0/38 | 1/40 | 0/29 | 0/37 | 0/36 |
| Monster | Tunneler | 0/64 | 0/61 | 0/73 | 0/71 | 0/66 | 1/69 | 0/72 |

## Act 3 deaths / encounters with at least one death

| Room | ID or opening roster | 00 | 0R | R0 | RR | 0E | E0 | EE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boss1 | Aeonglass Boss | 3/50 | 7/50 | 8/44 | 7/43 | 5/51 | 7/45 | 4/48 |
| Boss1 | Queen Boss | 0/48 | 1/43 | 2/47 | 2/47 | 0/49 | 3/48 | 3/48 |
| Boss1 | Test Subject Boss | 9/44 | 9/40 | 8/50 | 8/42 | 8/44 | 8/46 | 12/50 |
| Boss2 | Aeonglass Boss | 7/40 | 11/36 | 14/40 | 15/34 | 9/43 | 7/40 | 16/44 |
| Boss2 | Queen Boss | 5/37 | 6/36 | 9/39 | 13/36 | 6/35 | 8/36 | 5/36 |
| Boss2 | Test Subject Boss | 14/53 | 15/44 | 16/44 | 18/45 | 13/53 | 11/45 | 13/47 |
| Elite | Flail Knight + Magi Knight + Spectral Knight | 0/87 | 0/81 | 0/45 | 0/47 | 2/81 | 1/62 | 3/71 |
| Elite | Mecha Knight | 1/85 | 1/83 | 0/54 | 3/51 | 0/89 | 0/77 | 1/85 |
| Elite | Soul Nexus | 0/83 | 0/70 | 1/45 | 0/47 | 2/79 | 0/59 | 0/63 |
| Monster | Axebot | 1/22 | 0/21 | 0/25 | 1/26 | 0/23 | 0/25 | 0/26 |
| Monster | Cubex Construct + Cubex Construct + Punch Construct | 0/20 | 0/26 | 1/35 | 0/34 | 0/24 | 0/24 | 0/28 |
| Monster | Fabricator | 0/14 | 0/18 | 1/29 | 1/24 | 0/19 | 2/21 | 2/22 |
| Monster | Frog Knight | 0/24 | 0/23 | 0/30 | 1/31 | 0/30 | 0/31 | 0/26 |
| Monster | Scroll Of Biting + Scroll Of Biting + Scroll Of Biting + Scroll Of Biting | 0/18 | 0/18 | 1/20 | 2/22 | 0/17 | 0/19 | 0/21 |
| Monster | The Forgotten + The Lost | 0/28 | 0/29 | 1/26 | 1/26 | 0/26 | 0/26 | 0/25 |
