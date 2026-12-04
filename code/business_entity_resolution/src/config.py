"""Central paths and constants for the pipeline.

Paths can be overridden with environment variables so the same code runs on
any machine:
    ER_DATA_DIR   folder that contains train/ and test/ (default: student_resource/dataset)
    ER_WORK_DIR   folder for intermediate parquet/npz files (default: <project>/cache)
    ER_OUT_DIR    folder for the final TSV outputs (default: <project>/output)
"""
import os
from pathlib import Path

# code/business_entity_resolution/src/config.py -> project root is 3 levels up
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = Path(os.environ.get("ER_DATA_DIR", PROJECT_ROOT / "student_resource" / "dataset"))
WORK_DIR = Path(os.environ.get("ER_WORK_DIR", PROJECT_ROOT / "cache"))
OUT_DIR = Path(os.environ.get("ER_OUT_DIR", PROJECT_ROOT / "output"))

N_JOBS = int(os.environ.get("ER_N_JOBS", max(1, (os.cpu_count() or 2) - 2)))
# The sparse top-K product is memory-bandwidth bound: beyond ~16 threads it gets slower, not faster.
MATMUL_THREADS = int(os.environ.get("ER_MATMUL_THREADS", min(16, N_JOBS)))
SEED = 42
# Family-count features relative to the country average (ER_REL_FAMILY=1; used from v8 on).
RELATIVE_FAMILY = os.environ.get("ER_REL_FAMILY", "0") == "1"
# v8 feature set (house-number numeric distance + learned word-swap likelihoods); same switch.
V8_FEATURES = RELATIVE_FAMILY

for _d in (WORK_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def source_path(split: str, source: int) -> Path:
    """Raw TSV path, e.g. source_path('train', 2) -> .../train/train_source2.tsv."""
    return DATA_DIR / split / f"{split}_source{source}.tsv"


def records_path(split: str) -> Path:
    """Normalized records parquet (all three sources of one split)."""
    return WORK_DIR / f"{split}_records.parquet"
