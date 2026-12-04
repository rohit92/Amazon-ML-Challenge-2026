"""Combine two finished outputs by Source-1 country.

Rows of S1 records from --b-countries are taken from output B, all other S1 rows from output A, for
both matching_results.tsv and candidate_pairs.tsv. This is clean because a match never crosses
countries (train ground truth) and blocking runs per country, so the two parts do not interact.
Used for the final mix: US / India from the stage 2 with record-side features (validated gain),
France from the round-2 France-adapted ensemble (the record-side features were never validated on
French data and cut France's links further, while France is already under-linked).

Usage: python merge_by_country.py OUT_A OUT_B [--b-countries auto|France,...] --out-dir output_mix
       (folders relative to the project root)
"""
import argparse

import pandas as pd

import config


def unlabeled_countries():
    """Country labels that occur in test Source 1 but never in train Source 1 (no training labels)."""
    read = lambda split: pd.read_csv(config.DATA_DIR / split / f"{split}_source1.tsv", sep="\t", dtype=str,
                                     keep_default_na=False, usecols=[3]).iloc[:, 0]
    return sorted(set(read("test")) - set(read("train")))


def main(a, b, countries, out_dir):
    if countries == ["auto"]:
        countries = unlabeled_countries()
        print(f"countries without training labels: {countries}")
    s1 = pd.read_csv(config.DATA_DIR / "test" / "test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)
    use_b = set(s1.iloc[:, 0][s1.iloc[:, 3].isin(countries)])
    out = config.PROJECT_ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    for f in ("matching_results.tsv", "candidate_pairs.tsv"):
        da = pd.read_csv(config.PROJECT_ROOT / a / f, sep="\t", dtype=str, keep_default_na=False)
        db = pd.read_csv(config.PROJECT_ROOT / b / f, sep="\t", dtype=str, keep_default_na=False)
        assert list(da.columns) == list(db.columns), f"{f}: different columns"
        assert (da.iloc[:, 0].to_numpy() == db.iloc[:, 0].to_numpy()).all(), f"{f}: S1 rows differ in order"
        mb = da.iloc[:, 0].isin(use_b).to_numpy()
        col = da.columns[1]
        m = da.copy()
        m.loc[mb, col] = db.loc[mb, col].to_numpy()
        m.to_csv(out / f, sep="\t", index=False, encoding="utf-8")
        links = lambda d, mask: d.loc[mask, col].map(lambda x: len(x.split(",")) if x else 0).sum()
        print(f"{f}: {mb.sum():,} S1 rows ({', '.join(countries)}) from {b} ({links(db, mb):,} ids), "
              f"{(~mb).sum():,} from {a} ({links(da, ~mb):,} ids)", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_a")
    ap.add_argument("out_b")
    ap.add_argument("--b-countries", default="auto",
                    help="comma-separated country labels taken from OUT_B; auto = test countries absent from train")
    ap.add_argument("--out-dir", default="output_mix")
    x = ap.parse_args()
    main(x.out_a, x.out_b, x.b_countries.split(","), x.out_dir)
