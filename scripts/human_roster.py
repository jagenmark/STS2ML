"""Build the private HUM-02 roster from pinned local inventory and game exports."""
import hashlib
import json
from pathlib import Path
from collections import Counter
from schema14_human_pool import HumanPool, source_slot
from schema14_macro import vocabulary

ROOT = Path("artifacts/human-decks")


def eligible(row, vocab, safe_relics):
    relics = row["relics"]
    if len(set(relics)) != len(relics) or not all(
            r[6:].replace("_", "") in safe_relics for r in relics):
        return False
    if any(c["upgrades"] not in (0, 1) for c in row["deck"]):
        return False
    return all(i in vocab for i in [*relics, *row["potions"], *(c["id"] for c in row["deck"])])


def accepted(*, enchanted=False, reset=False):
    folder = Path("artifacts/v114-parity-inspect/MegaCrit.Sts2.Core.Models.Relics")
    safe = {p.stem.upper() for p in folder.glob("*.cs") if reset or "[Saved" not in p.read_text(encoding="utf8")}
    if not safe:
        raise ValueError("Missing versioned game source")
    # Only cosmetic, card reward or post-combat state in the pinned game.
    safe.update({"PAELSLEGION", "BYRDINE", "LASTINGCANDY", "PAELSWING", "SILKENTRESS",
                 "LAVAROCK", "SILVERCRUCIBLE", "FISHINGROD"})
    vocab = {json.loads(k)[2] for k in vocabulary()[0] if k.startswith('["str", "id", ')}
    ids = {json.loads(k)[2] for k in vocabulary()[0] if k.startswith('["str", "enchantment_state.id", ')} if enchanted or reset else set()
    base = HumanPool.load(ROOT, static_ids=ids, reset=reset)
    for group, games in sorted(base.groups.items()):
        for run, rows in games.items():
            slot = source_slot(run)
            if slot is not None:
                for row in rows:
                    if eligible(row, vocab, safe):
                        yield row


def build(reset=False):
    data = [bytearray() for _ in range(6)]
    counts = Counter()
    sources = set()
    for row in accepted(reset=reset):
        slot = source_slot(row["run_id"])
        data[slot % 6].extend(json.dumps(row, sort_keys=True, separators=(",",":")).encode()+b"\n")
        counts[row["act"], row["room"]] += 1
        sources.add(row["run_id"])
    print(counts, len(sources), sum(counts.values()))
    for i, buf in enumerate(data):
        if not buf:
            raise ValueError("Empty lane")
        digest = hashlib.sha256(buf).hexdigest()
        path = ROOT / f"roster-{digest}.jsonl"
        if not path.exists():
            with path.open("xb") as out:
                out.write(buf)
        if path.read_bytes() != buf:
            raise ValueError("Roster changed")
        print(i, digest, len(buf))


if __name__ == "__main__":
    import sys
    build(reset="--reset" in sys.argv)
