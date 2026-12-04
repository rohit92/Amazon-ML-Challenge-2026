"""Step 1: read the raw TSVs, normalize every record, and cache them as parquet.

Usage:  python preprocess.py [train|test ...]

Output: <WORK_DIR>/<split>_s<k>.parquet with columns
    id, country, name, addr, name_clean, name_core, name_skel, addr_clean, addr_nums, name_nonlatin
"""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import config
from normalize import normalize_record

CHUNK = 100_000
OUT_COLS = ["name_clean", "name_core", "name_skel", "addr_clean", "addr_nums", "name_nonlatin"]


def read_source(split: str, source: int) -> pd.DataFrame:
    """Read one raw source file with an explicit TAB separator and no quote handling."""
    df = pd.read_csv(
        config.source_path(split, source), sep="\t", dtype=str, keep_default_na=False,
        quoting=csv.QUOTE_NONE, encoding="utf-8",
    )
    df.columns = ["id", "name", "addr", "country"]
    return df


def _normalize_chunk(args):
    """Worker: normalize a list of (name, addr) pairs; returns column-wise lists."""
    names, addrs = args
    rows = [normalize_record(n, a) for n, a in zip(names, addrs)]
    return list(zip(*rows)) if rows else [[] for _ in OUT_COLS]


def normalize_frame(df: pd.DataFrame, pool: ProcessPoolExecutor) -> pd.DataFrame:
    """Add the normalized columns to df using all worker processes."""
    names, addrs = df["name"].tolist(), df["addr"].tolist()
    jobs = [(names[i:i + CHUNK], addrs[i:i + CHUNK]) for i in range(0, len(df), CHUNK)]
    cols = [[] for _ in OUT_COLS]
    for part in pool.map(_normalize_chunk, jobs):
        for c, vals in zip(cols, part):
            c.extend(vals)
    for name, vals in zip(OUT_COLS, cols):
        df[name] = vals
    df["country"] = df["country"].astype("category")
    return df


def part_path(split: str, source: int):
    return config.WORK_DIR / f"{split}_s{source}.parquet"


def main(splits):
    with ProcessPoolExecutor(max_workers=config.N_JOBS) as pool:
        for split in splits:
            for source in (1, 2, 3):
                t = time.time()
                df = normalize_frame(read_source(split, source), pool)
                df.to_parquet(part_path(split, source), index=False)
                print(f"{split} source{source}: {len(df):,} rows in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "test"])
