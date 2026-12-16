"""Audit only small synthetic receipts. No training process or simulator."""
import json

import pytest

from scripts.archive.perf_legacy import perf06_profile, perf06_workers


def test_phase_two_window_counts_both_partial_games(tmp_path, monkeypatch):
    segment = "c" * 32
    monkeypatch.setattr(perf06_workers, "MAIN", tmp_path)
    root = tmp_path / "train"
    root.mkdir()

    def save(kind, rows):
        (root/f"{kind}-100-{segment}.jsonl").write_text(
            "".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")

    records = [dict(version=j, manifest="test", horizon=2048, unique=49152, rows=49152,
                    learner_bf16=True, optimizer_steps=24, policy_lag=1, learner_start=j*16,
                    update_seconds=12, practice_episodes=200, practice_rejected=0,
                    practice_rows=6144-n) for j,n in enumerate([8, 24, 0], 100)]
    save("metrics", records)
    for seen in [False, True]:
        games = [dict(lane=2, version=100, offset=7, steps=63),
                 dict(lane=3, version=101, offset=99, steps=100)]
        if seen:
            games.append(dict(lane=0, version=102, offset=9, steps=34))
        save("episodes", games)
        out = perf06_workers.window(segment, 100, 102)
        assert out["dps"] == 3072 and out["decisions"] == 98304
        assert out["practice_rows"] == 12256 and out["underfilled"] == 2
        assert out["unmatched"] == (0 if seen else 24)
        assert (out["start_before"], out["end_after"]) == (1, int(seen))
    save("episodes", games + [games[0]])
    with pytest.raises(ValueError, match="Overlapping"):
        perf06_workers.window(segment, 100, 102)
    records[-1]["horizon"] = 1024
    save("metrics", records)
    with pytest.raises(ValueError, match="mixed"):
        perf06_workers.window(segment, 100, 102)


def test_paired_save_and_prefix_profile(tmp_path):
    def write(seq, group, **details):
        path = tmp_path/f"{group}-{seq:02}.json"
        data = dict(start=10, end=50, count=2048, version=seq+4100, sequence=seq, group=group, **details)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    for seq in range(2, 16):
        write(seq, "parent", calls=dict(receive_decode=8), elapsed=dict(receive_decode=8, wait=12),
              arrivals=[dict(group=j) for j in range(8)])
        for j in range(8):
            hosts = [dict(lane=j+8*k, cpu=8, prefix_commands=0, prefix_calls=0,
                          prefix_cpu=0, last_receive=25) for k in range(3)]
            calls = dict(sampling=6144, matrix=6147, public=6147, native=6100, single=44,
                         checkpoint=3, shard=3)
            extra = {}
            if j < 3:
                hosts[0].update(prefix_calls=1, prefix_commands=120, prefix_cpu=2, save_cpu=3)
                hosts[1]["capture_cpu"] = 4
                calls.update(prefix_receive=1, prefix_send=1, save_receive=4, save_send=4,
                             capture_receive=6, capture_send=6)
                extra["saves"] = dict(peak_text_bytes=2100, captures=6, restores=4, prefixes=1)
            path = write(seq, j, calls=calls, hosts=hosts, candidate=True, single=True,
                         process_cpu=9, ready=15, received=8, sending=41-j, elapsed={}, **extra)
    report = perf06_profile.summarize(tmp_path)
    assert report["last_sender"] == {0: 14} and report["map_saves"]
    worker = report["workers"][0]
    assert worker["skipped"] == 44*14 and worker["cache"]["restores"] == 56
    assert worker["cache"]["peak_text_bytes"] == 2100 and worker["prefix_calls"] == 14
    assert worker["mean_s"]["capture_cpu"] == 4e-9
    data = json.loads(path.read_bytes())
    data["calls"]["save_send"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Unmatched"):
        perf06_profile.summarize(tmp_path)
