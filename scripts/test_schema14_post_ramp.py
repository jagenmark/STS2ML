import pytest

import schema14_post_ramp as post


def test_first_eligible_panel_even_if_more_files_appear(tmp_path):
    assert post.TARGET == 31166
    assert post.mass(post.TARGET - 1) < .75 <= post.mass(post.TARGET)
    for name in ("v30208-192.json", "v30848-192.json", "v31165-192.json",
                 "v31166-16.json", "v31167-192.tmp", "v32000-192.json.bak"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="Waiting"):
        post.schedules(tmp_path)
    for v in (32000, 31232, 31552):
        (tmp_path / f"v{v}-192.json").touch()
    assert post.schedules(tmp_path) == [30848, 31165, 31232]


def route(p, pick, event=post.POTIONS, ids=("P", "P")):
    steps = [dict(menu=0, p=p, pick=pick)] * 2
    return dict(seed="s", menus=[dict(event=event, phase="event_choice",
                                      options=[dict(id=k, kind="choose_option") for k in ids])],
                acts={"1": dict(visits=[dict(floor=4, steps=steps)])})


def test_ambiguous_labels_never_enter_label_changes():
    a = dict(post.event_choices(route([.5, .5], 0), set()))
    b = dict(post.event_choices(route([.1, .9], 1), set()))
    assert len(a) == 1
    assert next(iter(a.values()))["tied"]
    assert not next(iter(b.values()))["tied"]
    assert post.event_comparison(a, b) == {"overlapping_ids_excluded": 1}


def test_only_first_nonancient_multichoice_record_per_visit():
    a = route([.001, .999], 1, "X", ("L", "R"))
    assert not list(post.event_choices(a, {"X"}))
    b = route([.6, .4], 0, "X", ("L", "R"))
    assert post.event_comparison(*[dict(post.event_choices(r, set())) for r in (a, b)]) == {
        "matched_labels": 1, "changed_label": 1}
    with pytest.raises(ValueError, match="Bad greedy"):
        list(post.event_choices(route([.4, .6], 0), set()))
