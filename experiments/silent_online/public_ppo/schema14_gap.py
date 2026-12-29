"""Paired solver pilot. Private selection only, never actor inputs or targets."""
from collections import defaultdict, deque
import json
import math
import os
from pathlib import Path
import random
import re

PREVIOUS = "gap15936-v1"
VERSION = "gap16080-v2"
V3_VERSION = "gap-v3"
V4_VERSION = "gap-v4"
V5_VERSION = "gap-v5"
V6_VERSION = "gap-v6"
V7_VERSION = "gap-v7"
V8_VERSION = "gap-v8"
V9_VERSION = "gap-v9"
V10_VERSION = "gap-v10"
SHARES = {"target": 3, "elite": 1, "seed": 2, "human": 2, "explore": 2}
TOTAL = sum(SHARES.values())
LIMIT = 2048 * TOTAL
ELITES = {
    (2, "MONSTER.INFESTED_PRISM"): "INFESTED_PRISM",
    (2, "MONSTER.DECIMILLIPEDE_SEGMENT_BACK|MONSTER.DECIMILLIPEDE_SEGMENT_FRONT|MONSTER.DECIMILLIPEDE_SEGMENT_MIDDLE"): "DECIMILLIPEDE",
    (3, "MONSTER.MECHA_KNIGHT"): "MECHA_KNIGHT",
    (3, "MONSTER.SOUL_NEXUS"): "SOUL_NEXUS",
}


# Omarchy recommendation-v22592.json, (combat_practice_share, seed_replay_share).
# Review offline with from_recommendation(). Never read a report in a worker.
WEIGHTS = {
    "MONSTER.TEST_SUBJECT": (0.1255649199951142, 0.46153846153846156),
    "MONSTER.AEONGLASS": (0.19396604372786122, 0.15384615384615385),
    "MONSTER.THE_INSATIABLE": (0.08586783925735922, 0),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.07011115182606571, 0.057692307692307696),
    "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT": (0.06901184805178942, 0.019230769230769232),
    "MECHA_KNIGHT": (0.06620251618419445, 0.019230769230769232),
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.05936240381091974, 0),
    "MONSTER.PHROG_PARASITE": (0.035055575913032856, 0.057692307692307696),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.012214486380847685, 0.038461538461538464),
    "DECIMILLIPEDE": (0.03810919750824478, 0.019230769230769232),
    "MONSTER.DEVOTED_SCULPTOR": (0.028093318675949674, 0),
    "MONSTER.KNOWLEDGE_DEMON": (0.02442897276169537, 0.019230769230769232),
    "MONSTER.TERROR_EEL": (0.02442897276169537, 0.019230769230769232),
    "MONSTER.CEREMONIAL_BEAST": (0, 0.019230769230769232),
    "MONSTER.CUBEX_CONSTRUCT|MONSTER.CUBEX_CONSTRUCT|MONSTER.PUNCH_CONSTRUCT": (0.012214486380847685, 0.019230769230769232),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.012214486380847685, 0.019230769230769232),
    "MONSTER.OVICOPTER": (0, 0.019230769230769232),
    "MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING": (0, 0.019230769230769232),
    "MONSTER.SOUL_FYSH": (0, 0.019230769230769232),
    "SOUL_NEXUS": (0.010138023696103577, 0.019230769230769232),
    "MONSTER.VANTOM": (0.01905459875412239, 0),
    "MONSTER.AXE_RUBY_RAIDER|MONSTER.BRUTE_RUBY_RAIDER|MONSTER.CROSSBOW_RUBY_RAIDER": (0.012214486380847685, 0),
    "MONSTER.BYRDONIS": (0.012214486380847685, 0),
    "MONSTER.CUBEX_CONSTRUCT": (0.012214486380847685, 0),
    "MONSTER.GREMLIN_MERC": (0.012214486380847685, 0),
    "MONSTER.HUNTER_KILLER": (0.012214486380847685, 0),
    "MONSTER.LEAF_SLIME_S|MONSTER.SLITHERING_STRANGLER|MONSTER.TWIG_SLIME_S": (0.012214486380847685, 0),
    "MONSTER.NIBBIT|MONSTER.NIBBIT": (0.012214486380847685, 0),
    "MONSTER.WATERFALL_GIANT": (0.012214486380847685, 0),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.006717967509466227, 0),
    "MONSTER.BYGONE_EFFIGY": (0.006229388054232319, 0),
    "INFESTED_PRISM": (0.003297911322828875, 0),
}

# Omarchy recommendation-v25664.json, (combat_practice_share, seed_replay_share).
WEIGHTS_V4 = {
    "MONSTER.TEST_SUBJECT": (0.1699801192842942, 0.38095238095238093),
    "MONSTER.AEONGLASS": (0.19843439363817095, 0.19047619047619047),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.08772365805168986, 0.11904761904761904),
    "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT": (0.08312624254473161, 0.0),
    "MONSTER.THE_INSATIABLE": (0.0820079522862823, 0.0),
    "DECIMILLIPEDE": (0.0636182902584493, 0.023809523809523808),
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.059766401590457256, 0.0),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.0, 0.047619047619047616),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.012425447316103379, 0.047619047619047616),
    "MONSTER.SOUL_FYSH": (0.0, 0.047619047619047616),
    "MONSTER.PHROG_PARASITE": (0.037276341948310136, 0.0),
    "INFESTED_PRISM": (0.032554671968190854, 0.0),
    "MONSTER.DEVOTED_SCULPTOR": (0.03168489065606361, 0.0),
    "MONSTER.ENTOMANCER": (0.024850894632206758, 0.0),
    "MONSTER.TERROR_EEL": (0.024850894632206758, 0.023809523809523808),
    "MONSTER.BOWLBUG_ROCK|MONSTER.BOWLBUG_SILK|MONSTER.SLUMBERING_BEETLE": (0.0, 0.023809523809523808),
    "MONSTER.CORPSE_SLUG|MONSTER.CORPSE_SLUG|MONSTER.CORPSE_SLUG": (0.0, 0.023809523809523808),
    "MONSTER.GREMLIN_MERC": (0.0, 0.023809523809523808),
    "MONSTER.VINE_SHAMBLER": (0.0, 0.023809523809523808),
    "MONSTER.WATERFALL_GIANT": (0.013543737574552685, 0.023809523809523808),
    "MECHA_KNIGHT": (0.012922465208747515, 0.0),
    "MONSTER.CHOMPER|MONSTER.CHOMPER": (0.012425447316103379, 0.0),
    "MONSTER.FABRICATOR": (0.012425447316103379, 0.0),
    "MONSTER.KNOWLEDGE_DEMON": (0.012425447316103379, 0.0),
    "MONSTER.THE_OBSCURA": (0.012425447316103379, 0.0),
    "MONSTER.CEREMONIAL_BEAST": (0.008697813121272364, 0.0),
    "MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING": (0.006833996023856859, 0.0),
    "MONSTER.AXE_RUBY_RAIDER|MONSTER.BRUTE_RUBY_RAIDER|MONSTER.CROSSBOW_RUBY_RAIDER": (0.0, 0.0),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.0, 0.0),
}

# Codex Cloud S15 SCRATCH-01 v512 (ema5m) 264/268 verified review (e182188a),
# (combat_practice_share, seed_replay_share).
WEIGHTS_V5 = {
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.1607893294354102, 0.16494845360824742),
    "MONSTER.TEST_SUBJECT": (0.0, 0.13402061855670103),
    "DECIMILLIPEDE": (0.10305134295633109, 0.05154639175257732),
    "MONSTER.KNOWLEDGE_DEMON": (0.06522930750959255, 0.08247422680412371),
    "MONSTER.AEONGLASS": (0.0045678786771423344, 0.07216494845360824),
    "INFESTED_PRISM": (0.07162433765759181, 0.030927835051546393),
    "MONSTER.DEVOTED_SCULPTOR": (0.06285401059747853, 0.0),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.006029599853827883, 0.061855670103092786),
    "MONSTER.THE_INSATIABLE": (0.041841768682623785, 0.061855670103092786),
    "MONSTER.WATERFALL_GIANT": (0.052073816919422616, 0.010309278350515464),
    "MONSTER.CEREMONIAL_BEAST": (0.02466654485656861, 0.041237113402061855),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.038735611182167, 0.010309278350515464),
    "MONSTER.THE_OBSCURA": (0.036543029417138675, 0.0),
    "MONSTER.VANTOM": (0.036543029417138675, 0.0),
    "MONSTER.BOWLBUG_ROCK|MONSTER.BOWLBUG_SILK|MONSTER.SLUMBERING_BEETLE": (0.018271514708569338, 0.030927835051546393),
    "MONSTER.CUBEX_CONSTRUCT|MONSTER.CUBEX_CONSTRUCT|MONSTER.PUNCH_CONSTRUCT": (0.018271514708569338, 0.030927835051546393),
    "MONSTER.SOUL_FYSH": (0.0, 0.030927835051546393),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.02265667823862598, 0.020618556701030927),
    "MONSTER.HUNTER_KILLER": (0.018271514708569338, 0.020618556701030927),
    "MONSTER.LOUSE_PROGENITOR": (0.0, 0.020618556701030927),
    "MONSTER.PHROG_PARASITE": (0.007308605883427736, 0.020618556701030927),
    "SOUL_NEXUS": (0.0, 0.020618556701030927),
    "MECHA_KNIGHT": (0.020098666179426274, 0.010309278350515464),
    "MONSTER.AXEBOT": (0.018271514708569338, 0.0),
    "MONSTER.CORPSE_SLUG|MONSTER.CORPSE_SLUG|MONSTER.CORPSE_SLUG": (0.018271514708569338, 0.0),
    "MONSTER.ENTOMANCER": (0.018271514708569338, 0.010309278350515464),
    "MONSTER.FABRICATOR": (0.018271514708569338, 0.0),
    "MONSTER.LEAF_SLIME_M|MONSTER.LEAF_SLIME_S|MONSTER.TWIG_SLIME_M|MONSTER.TWIG_SLIME_S": (0.018271514708569338, 0.0),
    "MONSTER.MYTE|MONSTER.MYTE": (0.018271514708569338, 0.010309278350515464),
    "MONSTER.OVICOPTER": (0.018271514708569338, 0.010309278350515464),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.018271514708569338, 0.0),
    "MONSTER.SLIMED_BERSERKER": (0.018271514708569338, 0.0),
    "MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING": (0.018088799561483647, 0.0),
    "MONSTER.BOWLBUG_EGG|MONSTER.BOWLBUG_NECTAR|MONSTER.BOWLBUG_ROCK": (0.0, 0.010309278350515464),
    "MONSTER.BYGONE_EFFIGY": (0.008039466471770508, 0.010309278350515464),
    "MONSTER.LIVING_SHIELD|MONSTER.TURRET_OPERATOR": (0.0, 0.010309278350515464),
    "MONSTER.SPINY_TOAD": (0.0, 0.010309278350515464),
    "MONSTER.CHOMPER|MONSTER.CHOMPER": (0.0, 0.0),
    "MONSTER.FLYCONID|MONSTER.SNAPPING_JAXFRUIT": (0.0, 0.0),
    "MONSTER.GLOBE_HEAD": (0.0, 0.0),
    "MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING": (0.0, 0.0),
    "MONSTER.THE_FORGOTTEN|MONSTER.THE_LOST": (0.0, 0.0),
}

# Codex Cloud S15 v1024 (ema5m) evaluation (260/264 verified openings, 4 solver edge cases isolated),
# (combat_practice_share, seed_replay_share). Validated offline with from_recommendation().
WEIGHTS_V6 = {
    "MONSTER.TEST_SUBJECT": (0.014320492624946298, 0.2682926829268293),
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.16497207503938136, 0.12195121951219512),
    "MONSTER.AEONGLASS": (0.06200773306601747, 0.13414634146341464),
    "DECIMILLIPEDE": (0.09007589861091221, 0.024390243902439025),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.06286696262351425, 0.06097560975609756),
    "MONSTER.THE_INSATIABLE": (0.0584276099097809, 0.024390243902439025),
    "MECHA_KNIGHT": (0.052556207933552916, 0.012195121951219513),
    "MONSTER.CEREMONIAL_BEAST": (0.014320492624946298, 0.04878048780487805),
    "MONSTER.KNOWLEDGE_DEMON": (0.044679936989832456, 0.024390243902439025),
    "MONSTER.FROG_KNIGHT": (0.042961477874838894, 0.0),
    "INFESTED_PRISM": (0.040670199054847485, 0.024390243902439025),
    "MONSTER.AXEBOT": (0.03766289560360876, 0.012195121951219513),
    "MONSTER.PHROG_PARASITE": (0.028640985249892597, 0.036585365853658534),
    "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT": (0.031218673922382933, 0.024390243902439025),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.02921380495489045, 0.012195121951219513),
    "MONSTER.ENTOMANCER": (0.028640985249892597, 0.024390243902439025),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.028640985249892597, 0.0),
    "MONSTER.WATERFALL_GIANT": (0.028640985249892597, 0.0),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.017614205928683947, 0.024390243902439025),
    "MONSTER.VANTOM": (0.014320492624946298, 0.024390243902439025),
    "MONSTER.CUBEX_CONSTRUCT": (0.014320492624946298, 0.0),
    "MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON": (0.014320492624946298, 0.0),
    "MONSTER.LIVING_SHIELD|MONSTER.TURRET_OPERATOR": (0.014320492624946298, 0.012195121951219513),
    "MONSTER.MYTE|MONSTER.MYTE": (0.014320492624946298, 0.0),
    "MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING": (0.014320492624946298, 0.0),
    "MONSTER.SOUL_FYSH": (0.014320492624946298, 0.0),
    "SOUL_NEXUS": (0.014320492624946298, 0.012195121951219513),
    "MONSTER.BOWLBUG_ROCK|MONSTER.BOWLBUG_SILK|MONSTER.SLUMBERING_BEETLE": (0.0, 0.012195121951219513),
    "MONSTER.BYGONE_EFFIGY": (0.0, 0.012195121951219513),
    "MONSTER.CHOMPER|MONSTER.CHOMPER": (0.0, 0.012195121951219513),
    "MONSTER.CUBEX_CONSTRUCT|MONSTER.CUBEX_CONSTRUCT|MONSTER.PUNCH_CONSTRUCT": (0.0, 0.012195121951219513),
    "MONSTER.GLOBE_HEAD": (0.0, 0.012195121951219513),
    "MONSTER.OVICOPTER": (0.0, 0.012195121951219513),
    "MONSTER.TERROR_EEL": (0.007303451238722613, 0.0),
    "MONSTER.BYRDONIS": (0.0, 0.0),
    "MONSTER.FLYCONID|MONSTER.SNAPPING_JAXFRUIT": (0.0, 0.0),
    "MONSTER.HUNTER_KILLER": (0.0, 0.0),
    "MONSTER.THE_FORGOTTEN|MONSTER.THE_LOST": (0.0, 0.0),
    "MONSTER.VINE_SHAMBLER": (0.0, 0.0),
}

# Codex Cloud S15 v2048 (ema5m) evaluation (248/253 verified openings, 5 solver edge cases isolated, job 666ad1d8),
# (combat_practice_share, seed_replay_share). Validated offline with from_recommendation().
WEIGHTS_V7 = {
    "MONSTER.TEST_SUBJECT": (0.10219085428613439, 0.43529411764705883),
    "MONSTER.AEONGLASS": (0.1807087193059844, 0.10588235294117647),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.1348331127775327, 0.11764705882352941),
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.0960152918688428, 0.03529411764705882),
    "MECHA_KNIGHT": (0.044111160123511246, 0.023529411764705882),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.024849286869578, 0.03529411764705882),
    "MONSTER.KNOWLEDGE_DEMON": (0.021467431260108805, 0.03529411764705882),
    "MONSTER.PHROG_PARASITE": (0.04352301132186443, 0.011764705882352941),
    "MONSTER.THE_INSATIABLE": (0.04293486252021761, 0.011764705882352941),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.027642993677400383, 0.011764705882352941),
    "MONSTER.CEREMONIAL_BEAST": (0.014703720041170414, 0.023529411764705882),
    "MONSTER.WATERFALL_GIANT": (0.03396559329510366, 0.0),
    "MONSTER.BYGONE_EFFIGY": (0.02940744008234083, 0.0),
    "DECIMILLIPEDE": (0.014703720041170414, 0.011764705882352941),
    "MONSTER.BOWLBUG_ROCK|MONSTER.BOWLBUG_SILK|MONSTER.SLUMBERING_BEETLE": (0.014703720041170414, 0.011764705882352941),
    "MONSTER.CALCIFIED_CULTIST|MONSTER.DAMP_CULTIST": (0.014703720041170414, 0.011764705882352941),
    "MONSTER.VANTOM": (0.014703720041170414, 0.011764705882352941),
    "MONSTER.AXEBOT": (0.019850022055580063, 0.0),
    "MONSTER.FABRICATOR": (0.017350389648581092, 0.0),
    "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT": (0.014703720041170414, 0.0),
    "MONSTER.FOGMOG": (0.014703720041170414, 0.0),
    "MONSTER.LEAF_SLIME_M|MONSTER.LEAF_SLIME_S|MONSTER.TWIG_SLIME_M|MONSTER.TWIG_SLIME_S": (0.014703720041170414, 0.0),
    "MONSTER.MAWLER": (0.014703720041170414, 0.0),
    "MONSTER.MYTE|MONSTER.MYTE": (0.014703720041170414, 0.0),
    "MONSTER.OVICOPTER": (0.014703720041170414, 0.0),
    "SOUL_NEXUS": (0.014703720041170414, 0.0),
    "MONSTER.CUBEX_CONSTRUCT|MONSTER.CUBEX_CONSTRUCT|MONSTER.PUNCH_CONSTRUCT": (0.0, 0.011764705882352941),
    "MONSTER.ENTOMANCER": (0.0, 0.011764705882352941),
    "MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON": (0.0, 0.011764705882352941),
    "MONSTER.GLOBE_HEAD": (0.0, 0.011764705882352941),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.0, 0.011764705882352941),
    "MONSTER.OWL_MAGISTRATE": (0.0, 0.011764705882352941),
    "MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING": (0.0, 0.011764705882352941),
    "MONSTER.THE_FORGOTTEN|MONSTER.THE_LOST": (0.0, 0.011764705882352941),
    "MONSTER.TWO_TAILED_RAT|MONSTER.TWO_TAILED_RAT|MONSTER.TWO_TAILED_RAT": (0.0, 0.011764705882352941),
    "INFESTED_PRISM": (0.0047051904131745325, 0.0),
    "MONSTER.BYRDONIS": (0.0, 0.0),
    "MONSTER.SKULKING_COLONY": (0.0, 0.0),
    "MONSTER.TERROR_EEL": (0.0, 0.0),
}

# Codex Cloud S15 v4096 (ema5m) evaluation (217/224 verified openings, 7 solver edge cases isolated, job e1a7ef43),
# (combat_practice_share, seed_replay_share). Validated offline with from_recommendation().
WEIGHTS_V8 = {
    "MONSTER.TEST_SUBJECT": (0.19872122762148337, 0.32142857142857145),
    "MONSTER.AEONGLASS": (0.14526854219948848, 0.17857142857142858),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.0959079283887468, 0.05357142857142857),
    "MONSTER.PHROG_PARASITE": (0.02557544757033248, 0.08928571428571429),
    "MECHA_KNIGHT": (0.08746803069053709, 0.0),
    "DECIMILLIPEDE": (0.0520460358056266, 0.03571428571428571),
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.044373401534526846, 0.017857142857142856),
    "INFESTED_PRISM": (0.04002557544757033, 0.03571428571428571),
    "MONSTER.THE_INSATIABLE": (0.03734015345268542, 0.0),
    "MONSTER.CUBEX_CONSTRUCT|MONSTER.CUBEX_CONSTRUCT|MONSTER.PUNCH_CONSTRUCT": (0.03670076726342711, 0.0),
    "MONSTER.BYRDONIS": (0.0, 0.03571428571428571),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.02762148337595908, 0.03571428571428571),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.0025575447570332483, 0.03571428571428571),
    "MONSTER.TERROR_EEL": (0.0, 0.03571428571428571),
    "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT": (0.03375959079283888, 0.017857142857142856),
    "MONSTER.BOWLBUG_NECTAR|MONSTER.BOWLBUG_ROCK|MONSTER.BOWLBUG_SILK": (0.0, 0.017857142857142856),
    "MONSTER.BYGONE_EFFIGY": (0.0, 0.017857142857142856),
    "MONSTER.CEREMONIAL_BEAST": (0.004603580562659846, 0.017857142857142856),
    "MONSTER.FUZZY_WURM_CRAWLER|MONSTER.SHRINKER_BEETLE": (0.0, 0.017857142857142856),
    "MONSTER.KNOWLEDGE_DEMON": (0.01278772378516624, 0.017857142857142856),
    "MONSTER.WATERFALL_GIANT": (0.01278772378516624, 0.017857142857142856),
    "MONSTER.THE_OBSCURA": (0.016368286445012786, 0.0),
    "MONSTER.DEVOTED_SCULPTOR": (0.013554987212276215, 0.0),
    "MONSTER.CALCIFIED_CULTIST|MONSTER.DAMP_CULTIST": (0.01278772378516624, 0.0),
    "MONSTER.ENTOMANCER": (0.01278772378516624, 0.0),
    "MONSTER.FABRICATOR": (0.01278772378516624, 0.0),
    "MONSTER.FOGMOG": (0.01278772378516624, 0.0),
    "MONSTER.FROG_KNIGHT": (0.01278772378516624, 0.0),
    "MONSTER.SOUL_FYSH": (0.01278772378516624, 0.0),
    "MONSTER.TWO_TAILED_RAT|MONSTER.TWO_TAILED_RAT|MONSTER.TWO_TAILED_RAT": (0.01278772378516624, 0.0),
    "SOUL_NEXUS": (0.01278772378516624, 0.0),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.010230179028132993, 0.0),
    "MONSTER.ASSASSIN_RUBY_RAIDER|MONSTER.AXE_RUBY_RAIDER|MONSTER.CROSSBOW_RUBY_RAIDER": (0.0, 0.0),
    "MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON": (0.0, 0.0),
    "MONSTER.HUNTER_KILLER": (0.0, 0.0),
    "MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING|MONSTER.SCROLL_OF_BITING": (0.0, 0.0),
}

# Codex Cloud S15 v5632 (40M ema) evaluation (208/211 verified openings, 3 solver edge cases isolated, job ba46b0c8),
# (combat_practice_share, seed_replay_share). Validated offline with from_recommendation().
WEIGHTS_V9 = {
    "MONSTER.TEST_SUBJECT": (0.14639546146395463, 0.3584905660377358),
    "MONSTER.AEONGLASS": (0.21378165213781652, 0.09433962264150944),
    "MONSTER.PHROG_PARASITE": (0.03929708039297081, 0.1509433962264151),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.08025460080254601, 0.09433962264150944),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.07084544070845442, 0.018867924528301886),
    "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT": (0.07001522070015222, 0.0),
    "DECIMILLIPEDE": (0.055348000553480006, 0.018867924528301886),
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.04137263041372631, 0.018867924528301886),
    "MONSTER.SKULKING_COLONY": (0.03929708039297081, 0.0),
    "MONSTER.CEREMONIAL_BEAST": (0.013837000138370002, 0.03773584905660377),
    "MONSTER.BYRDONIS": (0.03279369032793691, 0.0),
    "MONSTER.WATERFALL_GIANT": (0.026013560260135602, 0.018867924528301886),
    "MONSTER.AXEBOT": (0.022692680226926804, 0.0),
    "MONSTER.BYGONE_EFFIGY": (0.0, 0.018867924528301886),
    "MONSTER.CUBEX_CONSTRUCT": (0.0, 0.018867924528301886),
    "MONSTER.FLYCONID|MONSTER.SNAPPING_JAXFRUIT": (0.0, 0.018867924528301886),
    "MONSTER.INKLET|MONSTER.INKLET|MONSTER.INKLET": (0.0, 0.018867924528301886),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.013837000138370002, 0.018867924528301886),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.012868410128684102, 0.018867924528301886),
    "MONSTER.OVICOPTER": (0.013837000138370002, 0.018867924528301886),
    "MONSTER.SOUL_FYSH": (0.0, 0.018867924528301886),
    "MONSTER.TERROR_EEL": (0.0, 0.018867924528301886),
    "MONSTER.THE_INSATIABLE": (0.0, 0.018867924528301886),
    "MONSTER.KNOWLEDGE_DEMON": (0.018679950186799504, 0.0),
    "MONSTER.CHOMPER|MONSTER.CHOMPER": (0.013837000138370002, 0.0),
    "MONSTER.FABRICATOR": (0.013837000138370002, 0.0),
    "MONSTER.FROG_KNIGHT": (0.013837000138370002, 0.0),
    "MONSTER.THE_FORGOTTEN|MONSTER.THE_LOST": (0.013837000138370002, 0.0),
    "MONSTER.WRIGGLER|MONSTER.WRIGGLER|MONSTER.WRIGGLER|MONSTER.WRIGGLER": (0.012868410128684102, 0.0),
    "MECHA_KNIGHT": (0.010516120105161201, 0.0),
    "INFESTED_PRISM": (0.010101010101010102, 0.0),
    "MONSTER.CALCIFIED_CULTIST|MONSTER.DAMP_CULTIST": (0.0, 0.0),
    "MONSTER.HUNTER_KILLER": (0.0, 0.0),
    "MONSTER.LEAF_SLIME_M|MONSTER.LEAF_SLIME_S|MONSTER.TWIG_SLIME_M|MONSTER.TWIG_SLIME_S": (0.0, 0.0),
    "MONSTER.VANTOM": (0.0, 0.0),
}

# Codex Cloud S15 v6656 (40M ema) evaluation (161/165 verified non-anchor openings, job 1dde4d1b,
# anchor-free recommendation-v6656-clean.json), (combat_practice_share, seed_replay_share).
# Validated offline with from_recommendation().
WEIGHTS_V10 = {
    "MONSTER.TEST_SUBJECT": (0.22926525529265254, 0.2972972972972973),
    "MONSTER.AEONGLASS": (0.14881693648816938, 0.05405405405405406),
    "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM": (0.06039850560398505, 0.10810810810810811),
    "MONSTER.CRUSHER|MONSTER.ROCKET": (0.07048567870485678, 0.02702702702702703),
    "MONSTER.PHROG_PARASITE": (0.06326276463262764, 0.05405405405405406),
    "DECIMILLIPEDE": (0.02826899128268991, 0.05405405405405406),
    "MONSTER.CEREMONIAL_BEAST": (0.03075965130759651, 0.05405405405405406),
    "MONSTER.FLYCONID|MONSTER.SNAPPING_JAXFRUIT": (0.0, 0.05405405405405406),
    "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER": (0.03636363636363636, 0.05405405405405406),
    "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT": (0.05043586550435865, 0.02702702702702703),
    "MONSTER.BYGONE_EFFIGY": (0.037359900373599, 0.02702702702702703),
    "MONSTER.KNOWLEDGE_DEMON": (0.03686176836861768, 0.02702702702702703),
    "INFESTED_PRISM": (0.031133250311332503, 0.0),
    "MONSTER.FABRICATOR": (0.030510585305105857, 0.0),
    "MONSTER.BYRDONIS": (0.0, 0.02702702702702703),
    "MONSTER.CALCIFIED_CULTIST|MONSTER.DAMP_CULTIST": (0.012453300124533, 0.02702702702702703),
    "MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON": (0.0, 0.02702702702702703),
    "MONSTER.HUNTER_KILLER": (0.0, 0.02702702702702703),
    "MONSTER.SLIMED_BERSERKER": (0.0, 0.02702702702702703),
    "MONSTER.TERROR_EEL": (0.0, 0.02702702702702703),
    "MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST": (0.024906600249066, 0.0),
    "MONSTER.THE_INSATIABLE": (0.024906600249066, 0.0),
    "MECHA_KNIGHT": (0.01718555417185554, 0.0),
    "MONSTER.AXEBOT": (0.015940224159402244, 0.0),
    "MONSTER.ENTOMANCER": (0.012453300124533, 0.0),
    "MONSTER.LAGAVULIN_MATRIARCH": (0.012453300124533, 0.0),
    "MONSTER.DEVOTED_SCULPTOR": (0.011332503113325032, 0.0),
    "MONSTER.TUNNELER": (0.010958904109589041, 0.0),
    "MONSTER.VANTOM": (0.00261519302615193, 0.0),
    "MONSTER.SOUL_FYSH": (0.0008717310087173102, 0.0),
    "MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON|MONSTER.EXOSKELETON": (0.0, 0.0),
    "MONSTER.FLYCONID|MONSTER.LEAF_SLIME_M": (0.0, 0.0),
    "MONSTER.SKULKING_COLONY": (0.0, 0.0),
    "MONSTER.WATERFALL_GIANT": (0.0, 0.0),
}


def from_recommendation(path):
    rows = json.loads(Path(path).read_bytes())
    rows = rows.get("per_encounter_recommendations") if isinstance(rows, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing encounter recommendations")
    weights = {}
    for row in rows:
        name = row.get("encounter") if isinstance(row, dict) else None
        if (not isinstance(name, str) or name in weights or
                (name not in ELITES.values() and not re.fullmatch(
                    r"MONSTER\.[A-Z0-9_]+(?:\|MONSTER\.[A-Z0-9_]+)*", name))):
            raise ValueError("Invalid or duplicate encounter")
        pair = row.get("combat_practice_share"), row.get("seed_replay_share")
        if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in pair):
            raise ValueError("Invalid encounter share")
        weights[name] = pair
    if any(not math.isclose(math.fsum(column), 1., abs_tol=1e-8)
           for column in zip(*weights.values())):
        raise ValueError("Encounter shares must each sum to one")
    return weights


def elite(group):
    return ELITES.get((group[0], group[3])) if group[1] == "Elite" else None


def current_version():
    val = os.getenv("STS2_S14_GAP")
    if val in (V3_VERSION, V4_VERSION, V5_VERSION, V6_VERSION, V7_VERSION, V8_VERSION, V9_VERSION, V10_VERSION):
        return val
    return VERSION


def _is_weighted(version=None):
    return (version or current_version()) in (V3_VERSION, V4_VERSION, V5_VERSION, V6_VERSION, V7_VERSION, V8_VERSION, V9_VERSION, V10_VERSION)


def _table(version=None):
    ver = version or current_version()
    if ver == V10_VERSION:
        return WEIGHTS_V10
    if ver == V9_VERSION:
        return WEIGHTS_V9
    if ver == V8_VERSION:
        return WEIGHTS_V8
    if ver == V7_VERSION:
        return WEIGHTS_V7
    if ver == V6_VERSION:
        return WEIGHTS_V6
    if ver == V5_VERSION:
        return WEIGHTS_V5
    if ver == V4_VERSION:
        return WEIGHTS_V4
    return WEIGHTS


ORDER = (PREVIOUS, VERSION, V3_VERSION, V4_VERSION, V5_VERSION, V6_VERSION, V7_VERSION, V8_VERSION, V9_VERSION, V10_VERSION)


def compatible(version):
    return version in ORDER and ORDER.index(version) <= ORDER.index(current_version())


def restore_debt(version, debt):
    old = version == PREVIOUS
    expected = SHARES.keys() - {"elite"} if old else SHARES.keys()
    if (not compatible(version) or debt.keys() != expected or
            any(type(v) is not int or abs(v) > (10240 if old else LIMIT) for v in debt.values())):
        raise ValueError("Invalid solver debt")
    if not old:  # v3 only changes ticket order, so v2 row debt carries over exactly.
        return debt.copy()
    # Preserve the combined targeted balance and the other balances in decision units.
    result = {k: 2*v for k,v in debt.items()}
    result["elite"] = result["target"] // 4
    result["target"] -= result["elite"]
    return result


TARGET = {"MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM", "MONSTER.AEONGLASS", "MONSTER.TEST_SUBJECT"}
REPLAY = {"MONSTER.TEST_SUBJECT", "MONSTER.CRUSHER|MONSTER.ROCKET"}


def enabled():
    return os.getenv("STS2_S14_GAP") in (VERSION, V3_VERSION, V4_VERSION, V5_VERSION, V6_VERSION, V7_VERSION, V8_VERSION, V9_VERSION, V10_VERSION)


def training(seed):
    m = re.fullmatch(r"S14_TRAIN_(\d+)_(\d+)_\d+", seed)
    return bool(m and int(m[2]) < 24 and int(m[1]) == 141 + int(m[2]))


def label(plans, items, recent, generation):
    # Keep every original reservation and use cap. Give each source to at
    # most one replay queue. Rotate first assignment between workers.
    seen = set(recent)
    for offset in range(6):
        lane = (generation + offset) % 6
        if _is_weighted():
            _weighted_lane(plans[lane], items, seen, generation, lane)
            continue
        allocated = 0
        for i, ticket in enumerate(plans[lane]):
            key, _, _, mode, *_ = ticket
            kind, seed = ("human" if mode == "mix" else "explore"), None
            if not key.startswith("mix/"):
                e = items[key]
                enemy = e["group"][3]
                source = e["seed"]
                low_subject = enemy == "MONSTER.TEST_SUBJECT" and e["group"][4] < 2
                macro = enemy in REPLAY and (enemy not in TARGET or low_subject)
                if allocated < 3 and macro and source not in seen and training(source):
                    kind, seed = "seed", source
                    seen.add(source)
                    allocated += 1
                elif elite(e["group"]) and training(source):
                    kind = "elite"
                elif enemy in TARGET and not low_subject and (i + lane + generation) % 4:
                    # Preserve a quarter of these tickets for ordinary human chain draws.
                    kind = "target"
            plans[lane][i] = (*ticket, kind, seed)
    return plans


def _weights(group, version=None):
    # Named elites require the exact act and room as well as the monster ids.
    return _table(version).get(elite(group) or group[3], (0, 0))


def _valid_target(entry, version):
    if not entry:
        return False
    group = entry["group"]
    if _is_weighted() and not training(entry["seed"]):
        return False
    if _is_weighted(version):
        return bool(_weights(group, version)[0])
    return group[3] in TARGET or (version == VERSION and elite(group) and training(entry["seed"]))


def _replay_group(enemy):
    if not _is_weighted():
        return enemy in REPLAY
    # Reached counters only have monster ids, unlike the verified source opening.
    name = next((name for (_, ids), name in ELITES.items() if ids == enemy), enemy)
    return bool(_table().get(name, (0, 0))[1])


def _draw(queues, column, rng, table=None):
    # Draw an encounter, not a ticket. Bank abundance must not multiply its share.
    weights = table or _table()
    while queues:
        names = list(queues)
        name = rng.choices(names, [weights[n][column] for n in names])[0]
        yield queues[name].popleft()
        if not queues[name]:
            del queues[name]


def _weighted_lane(plan, items, seen, generation, lane):
    ver = current_version()
    weights = _table(ver)
    rng = random.Random(f"{ver}/{generation}/{lane}")
    replay = defaultdict(deque)
    candidates = []
    for i, ticket in enumerate(plan):
        key = ticket[0]
        if key.startswith("mix/"):
            continue
        entry = items[key]
        if not training(entry["seed"]):
            raise ValueError("Non-training opening")
        group = entry["group"]
        named_elite = elite(group)
        name = named_elite or group[3]
        practice_weight, seed_weight = weights.get(name, (0, 0))
        if seed_weight and entry["seed"] not in seen:
            replay[name].append(i)
        if practice_weight and (named_elite or (i + lane + generation) % 4):
            candidates.append((i, "elite" if named_elite else "target", name))

    # Reserve replays first, then order the remaining micro queues. A ticket
    # belongs to exactly one FIFO and the original per-lane use caps still hold.
    ordered = []
    reserved = set()
    for i in _draw(replay, 1, rng, weights):
        seed = items[plan[i][0]]["seed"]
        if seed in seen:
            continue
        seen.add(seed)
        reserved.add(i)
        ordered.append((*plan[i], "seed", seed))
        if len(ordered) == 3:
            break
    # Remove replay tickets before sampling so the two distributions are independent.
    micro = {"target": defaultdict(deque), "elite": defaultdict(deque)}
    for i, kind, name in candidates:
        if i not in reserved:
            micro[kind][name].append(i)
    for kind, queues in micro.items():
        for i in _draw(queues, 0, rng, weights):
            reserved.add(i)
            ordered.append((*plan[i], kind, None))
    for i, ticket in enumerate(plan):
        if i not in reserved:
            ordered.append((*ticket, "human" if ticket[3] == "mix" else "explore", None))
    plan[:] = ordered


def consumed(plan, used):
    # Independent FIFO prefixes. Reject skips, repeats and foreign tickets.
    buckets = defaultdict(deque)
    keys = {}
    for ticket in plan:
        keys[ticket[0]] = ticket
        buckets[ticket[8]].append(ticket[0])
    if len(keys) != len(plan):
        raise ValueError("Duplicate gap reservation")
    for key in used:
        q = buckets[keys[key][8]] if key in keys else None
        if not q or q.popleft() != key:
            raise ValueError("Solver curriculum dispatch mismatch")
    return [keys[k] for k in used]


def next_ticket(plan, debt):
    available = {ticket[8] for ticket in plan}
    kind = max((k for k in SHARES if k in available), key=debt.get)
    i = next(i for i, t in enumerate(plan) if t[8] == kind)
    t = plan[i]
    del plan[i]
    return t


def charge(debt, kind):
    for k, weight in SHARES.items():
        # Bound catch-up if a queue runs dry.
        debt[k] = max(-LIMIT, min(LIMIT, debt[k] + weight - TOTAL * (kind == k)))


def practice(base):
    class Allocated(base):
        replay_seed = None
        targeted = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.debt = dict.fromkeys(SHARES, 0)

        def take(self):
            self.replay_seed = None
            self.targeted = False
            sel = self.selection
            if not self.reserved or not sel.plan:
                return super().take()
            t = next_ticket(sel.plan, self.debt)
            if t[8] == "seed":
                from schema14_bank import unpack
                entry, _ = unpack(t[2])
                if (not training(t[9]) or entry["seed"] != t[9] or entry["digest"] != t[0]
                        or not (_weights(entry["group"])[1] if _is_weighted()
                                else entry["group"][3] in REPLAY)):
                    raise ValueError("Non-training seed")
                enemy = entry["group"][3].split("|")[0].removeprefix("MONSTER.")
                sel.metrics["gap_seed_from_"+enemy] += 1
                self.replay_seed = t[9]
                sel.used.append(t[0])
                sel.metrics["seed_starts"] += 1
                return False
            self.targeted = t[8] in ("target", "elite")
            sel.plan.appendleft(t[:8])
            if self.targeted:
                # A solver target must retain its real deck even on boss one.
                from schema14_curriculum import Report
                entry = Report.take(sel, self.cache)
                if _is_weighted() and not _valid_target(entry, current_version()):
                    raise ValueError("Invalid weighted opening")
                return entry
            return super().take()

        def capture_map(self, frame, action):
            if not self.replay_seed:
                super().capture_map(frame, action)

        def transition(self, before, frame):
            if self.reserved:
                if self.replay_seed:
                    kind = "seed"
                elif self.active and "human_source" in self.active:
                    kind = "human"
                elif self.active and self.targeted:
                    kind = "elite" if elite(self.active["group"]) else "target"
                else:
                    kind = "explore"
                charge(self.debt, kind)
                self.selection.metrics["gap_"+kind+"_rows"] += 1
                if kind == "elite":
                    self.selection.metrics["gap_opening_"+elite(self.active["group"])] += 1
                if kind == "target":
                    enemy = self.active["group"][3].split("|")[0].removeprefix("MONSTER.")
                    self.selection.metrics["gap_opening_"+enemy] += 1
                if self.replay_seed:
                    if not frame.done and frame.state.get("in_combat") and not before.state.get("in_combat"):
                        board = frame.state.get("combat_state") or frame.state
                        group = "|".join(sorted(e["id"] for e in board.get("enemies", ())))
                        if _replay_group(group):
                            self.selection.metrics["gap_seed_reached_"+group.split("|")[0][8:]] += 1
                    return frame  # Full game, no recursive tickets or fresh statistics.
            return super().transition(before, frame)

        def checkpoint(self):
            d = super().checkpoint()
            if self.reserved:
                d["gap"] = dict(version=current_version(), debt=self.debt.copy(),
                                seed=self.replay_seed if self.c._frame is not None else None,
                                targeted=bool(self.active and self.targeted))
            return d

        def restore(self, data, snapshot):
            if "gap" in data:
                g = data["gap"]
                if (not self.reserved
                        or type(g["targeted"]) is not bool
                        or (g["targeted"] and not _valid_target(data["active"], g["version"]))
                        or (g["seed"] is not None and (not training(g["seed"]) or data["active"]
                            or data["fresh"] or not snapshot or snapshot["seed"] != g["seed"]))):
                    raise ValueError("Invalid solver stream")
                self.debt = restore_debt(g["version"], g["debt"])
                self.replay_seed, self.targeted = g["seed"], g["targeted"]
            return super().restore(data, snapshot)

    return Allocated
