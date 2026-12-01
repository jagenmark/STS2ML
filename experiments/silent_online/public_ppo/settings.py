import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
OUTPUT = REPO / "artifacts/transformer-helmer-1129"
PATCH_RUNTIME = Path(runtime).resolve() if (runtime := os.getenv("PUBLIC_PATCH_RUNTIME")) else None
