"""Reconstruct one REG-07 panel in a fresh CPython 3.14 actor process."""

from contextlib import redirect_stdout
from io import BytesIO
import os
from pathlib import Path
import sys
from zipfile import ZipFile


ART = Path(__file__).resolve().parents[1] / "artifacts"
LAB = ART / "schema13-pilots/run-trend-v205xx"
MODELS = ART / "public-ppo-schema13-v114-main/train"
SOURCE = ART / "schema13-pilots/matched-v20570-src"
SEEDS = {21292: 21163, 21503: 21164}
MIN_GIB = 5.5


def capture(behavior: int) -> BytesIO:
    """Return all 24,576 verified decisions and the historical probes in memory.

    Run once per process. The frozen actor reads its seed and settings at import.
    """
    if behavior not in SEEDS:
        raise ValueError("Expected behavior version 21292 or 21503")
    if "ppo_timed" in sys.modules:
        raise RuntimeError("Start a fresh actor process for each panel")
    sys.path[:0] = [str(LAB / "update-src"), str(SOURCE)]
    for key in list(os.environ):
        if key.startswith("PUBLIC_"):
            del os.environ[key]
    os.environ.update(
        PYTHONPATH=str(SOURCE), OPENBLAS_NUM_THREADS="1", DOTNET_TieredCompilation="0",
        PUBLIC_MODEL_SCHEMA="13", PUBLIC_ACT_LIST="seeded", PUBLIC_COMMIT_SMITH="1",
        PUBLIC_ACTOR_LANES="2", PUBLIC_HORIZON="1024", PUBLIC_GAMMA="1.0",
        PUBLIC_TRAIN_SEED=str(SEEDS[behavior]), PUBLIC_SCHEMA13_FASTWIRE="1",
        PUBLIC_SCHEMA13_INFERENCE="native",
        PUBLIC_PATCH_RUNTIME=str(ART / "public-ppo-schema13-v114-fast17"),
        PUBLIC_SCHEMA13_DLL=str(ART / "public-ppo-schema13-fp32/schema13_tokens7.dll"),
    )
    import critic_update as study
    from frozen_win_audit import verify_weights

    panel = LAB / f"targets-{behavior}"
    study.require_resources(panel, MIN_GIB)
    weights = verify_weights(MODELS, (behavior, behavior + 1))
    hashes = {str(version): sha for version, sha in weights.items()}
    study.receipt(behavior + 1, hashes)
    memory = BytesIO()
    with redirect_stdout(sys.stderr), ZipFile(memory, "w") as archive:
        cfg = study.step.capture(panel, MODELS, archive, MIN_GIB, behavior=behavior, all_rows=True)
        expected = ["probe"] + [
            f"train{block}-{offset}" for block in range(study.BLOCKS)
            for offset in range(0, study.WIDTH * study.LANES, 256)
        ]
        if cfg["weights"] != hashes or archive.namelist() != expected:
            raise ValueError("Unexpected REG-07 weights or incomplete panel")
    study.require_resources(panel, MIN_GIB)
    memory.seek(0)
    return memory
