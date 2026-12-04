"""End-to-end entry point for pipeline A and the final two-pipeline ensemble.

Each stage runs as its own process, so its memory is released afterwards. Stages 13+ need the
exports of pipeline B (in src/pipeline_b): its validation and test
final probabilities, and its France-adapted test probabilities.

   0  learn_translit.py                 native-script -> English word dictionary (training matches)
   1  preprocess.py                     normalize all records -> parquet
   2  blocking.py test                  addr + comb (S1 -> S2/S3) and rev (S2/S3 -> S1) passes
   3  blocking.py train                 same, on train
   4  train.py                          stage-1 LightGBM, distractor weight 1.9, word-swap stats
   5  predict.py                        stage-1 probabilities for all test candidates
   6  stage2.py --prep                  stage-1 predictions for held-out part 3
   7  train_ce.py                       cross-encoder v1 (multilingual-e5-small, 1.5M + 1.5M pairs)
   8  train_ce.py ... --out ce_model_v2 cross-encoder v2 (3M + 3M pairs, hard negatives top-12)
   9  score_ce.py                       CE v1 scores (part 1, part 3, test)
  10  score_ce.py --model ce_model_v2   CE v2 scores
  11  stage2.py                         stage 2 with both cross-encoders, decision rule tuned on part 3
  12  stage2.py --predict               pipeline-A test probabilities (test_probs_stage2.npy)
  13  compare_ensemble.py               ensemble weight + decision rule on S1 held out in A and B
  14-19  France self-training, round 1  pseudo-labels where A and B agree -> fine-tune both CEs ->
                                        re-score France only -> test_probs_stage2_fr2.npy
  20-26  France self-training, round 2  pseudo-labels from the France-adapted A and B + 150k
                                        look-alike S1-S1 pairs as certain negatives -> fine-tune
                                        both CEs from their original weights -> test_probs_stage2_r2.npy
  [--cotrain] France co-training        as round 2, plus pairs where B is sure and A is not
                                        -> test_probs_stage2_co.npy
  then:
     France ensemble                    ensemble.py with B's France-adapted export
     stage 2 + record-side features     stage2.py with ER_S2_TSIDE=1 (tag _ts), evaluated on part 3
     ensemble weight + rule (_ts)       compare_ensemble.py on part3_stage2_ts.parquet
     stage-2 test prediction (_ts)      with the France round-2 cross-encoder scores
     ensemble (_ts)                     ensemble.py -> output_ens_ts
     merge by country                   countries without training labels (France) from the France
                                        ensemble, the others from output_ens_ts
     name-less record rule              brand_rule.py --hn-first (acronym / brand records linked by
                                        exact house number + address, precision-gated per country)
                                        -> output/matching_results.tsv, output/candidate_pairs.tsv

Candidate set: blocking gives ~59 candidates per S1; the stage-1 LightGBM prunes them (prune.py), and
the cross-encoders, stage 2 and the ensemble only score that selection (plus pipeline B's own
candidates), ~25 per S1 in candidate_pairs.tsv.

Usage (from this src/ folder):
  python run_pipeline.py --b-val B_VAL.tsv.gz --b-test B_TEST.tsv.gz --b-test-fr B_FR_TEST.tsv.gz \
                         [--b-test-fr-final B_FR_FINAL_TEST.tsv.gz] [--cotrain] [--from-stage N] [--to-stage N]
  Final submission (pipeline B exports in ../../../pipeline_b_exports):
  python run_pipeline.py --b-val v6_val_final.tsv.gz --b-test v4_test_final.tsv.gz \
                         --b-test-fr v4fr_test_final.tsv.gz --b-test-fr-final v6_test_final.tsv.gz --cotrain
    (the France self-training rounds used B's v4 / v4fr exports; the final ensemble uses B's v6)
  python run_pipeline.py ... --list      # print the numbered stages and exit
"""
import argparse
import os
import subprocess
import sys
import time

BLOCK = ["--fwd", "addr:20,comb:30", "--k-rev", "4"]
TS = {"ER_S2_TSIDE": "1", "ER_S2_TAG": "_ts"}


def stages(a):
    b_fr_final = a.b_test_fr_final or a.b_test_fr
    s = [
        ("learn transliteration", ["learn_translit.py"], {}),
        ("preprocess", ["preprocess.py", "train", "test"], {}),
        ("blocking (test)", ["blocking.py", "test", *BLOCK], {}),
        ("blocking (train)", ["blocking.py", "train", *BLOCK], {}),
        ("train stage 1", ["train.py", "--train-frac", "0.4", "--valid-frac", "0.1", "--w-distractor", "1.9"], {}),
        ("predict stage 1", ["predict.py"], {}),
        ("stage-2 prep (part 3)", ["stage2.py", "--prep"], {}),
        ("train cross-encoder v1", ["train_ce.py"], {}),
        ("train cross-encoder v2", ["train_ce.py", "--n-pos", "3000000", "--n-neg", "3000000", "--hard-k", "12",
                                    "--out", "ce_model_v2"], {}),
        ("score cross-encoder v1", ["score_ce.py"], {}),
        ("score cross-encoder v2", ["score_ce.py", "--model", "ce_model_v2", "--suffix", "_v2"], {}),
        ("train stage 2", ["stage2.py"], {}),
        ("predict stage 2", ["stage2.py", "--predict"], {}),
        ("ensemble weight + rule", ["compare_ensemble.py", a.b_val, "--ours", "part3_stage2.parquet", "--col", "q"], {}),
        # France self-training, round 1
        ("France r1: pseudo-labels", ["france_pseudo.py", "--country", "France", "--n", "150000",
                                      "--other", a.b_test, "--other-col", "p_final"], {}),
        ("France r1: CE v2", ["train_ce.py", "--init", "ce_model_v2", "--pseudo", "pseudo_fr.parquet", "--n-pos", "150000",
                              "--n-neg", "150000", "--hard-k", "12", "--lr", "2e-5", "--out", "ce_model_v2_fr"], {}),
        ("France r1: score CE v2", ["score_ce.py", "--model", "ce_model_v2_fr", "--sets", "test", "--country", "France",
                                    "--suffix", "_v2_fr"], {}),
        ("France r1: CE v1", ["train_ce.py", "--init", "ce_model", "--pseudo", "pseudo_fr.parquet", "--n-pos", "150000",
                              "--n-neg", "150000", "--lr", "2e-5", "--out", "ce_model_fr1"], {}),
        ("France r1: score CE v1", ["score_ce.py", "--model", "ce_model_fr1", "--sets", "test", "--country", "France",
                                    "--suffix", "_fr1"], {}),
        ("France r1: stage 2", ["stage2.py", "--predict", "--ce-override", "ce_test_fr1.npy,ce_test_v2_fr.npy",
                                "--override-sfx", ",_v2", "--out-dir", "output_fr1"],
         {"ER_OVERRIDE_PROBS": "test_probs_stage2_fr2.npy"}),
        # France self-training, round 2
        ("France r2: pseudo-labels", ["france_pseudo.py", "--country", "France", "--n", "400000", "--other", a.b_test_fr,
                                      "--other-col", "p_final", "--ours-probs", "test_probs_stage2_fr2.npy",
                                      "--out-name", "pseudo_fr_r2.parquet", "--s1s1", "150000"], {}),
        ("France r2: CE v2", ["train_ce.py", "--init", "ce_model_v2", "--pseudo", "pseudo_fr_r2.parquet", "--n-pos", "200000",
                              "--n-neg", "200000", "--hard-k", "12", "--lr", "2e-5", "--out", "ce_model_v2_fr_r2"], {}),
        ("France r2: score CE v2", ["score_ce.py", "--model", "ce_model_v2_fr_r2", "--sets", "test", "--country",
                                    "France", "--suffix", "_v2_fr_r2"], {}),
        ("France r2: CE v1", ["train_ce.py", "--init", "ce_model", "--pseudo", "pseudo_fr_r2.parquet", "--n-pos", "200000",
                              "--n-neg", "200000", "--lr", "2e-5", "--out", "ce_model_fr1_r2"], {}),
        ("France r2: score CE v1", ["score_ce.py", "--model", "ce_model_fr1_r2", "--sets", "test", "--country", "France",
                                    "--suffix", "_fr1_r2"], {}),
        ("France r2: stage 2", ["stage2.py", "--predict", "--ce-override", "ce_test_fr1_r2.npy,ce_test_v2_fr_r2.npy",
                                "--override-sfx", ",_v2", "--out-dir", "output_fr2"],
         {"ER_OVERRIDE_PROBS": "test_probs_stage2_r2.npy"}),
    ]
    fr_probs = "test_probs_stage2_r2.npy"
    if a.cotrain:
        s += [
            ("France co-training: pseudo-labels", ["france_pseudo.py", "--country", "France", "--n", "400000", "--other",
                                                   a.b_test_fr, "--other-col", "p_final", "--ours-probs", fr_probs,
                                                   "--out-name", "pseudo_fr_co.parquet", "--s1s1", "150000",
                                                   "--cotrain", "100000"], {}),
            ("France co-training: CE v2", ["train_ce.py", "--init", "ce_model_v2", "--pseudo", "pseudo_fr_co.parquet",
                                           "--n-pos", "200000", "--n-neg", "200000", "--hard-k", "12", "--lr", "2e-5",
                                           "--out", "ce_model_v2_fr_co"], {}),
            ("France co-training: score CE v2", ["score_ce.py", "--model", "ce_model_v2_fr_co", "--sets", "test",
                                                 "--country", "France", "--suffix", "_v2_fr_co"], {}),
            ("France co-training: CE v1", ["train_ce.py", "--init", "ce_model", "--pseudo", "pseudo_fr_co.parquet",
                                           "--n-pos", "200000", "--n-neg", "200000", "--lr", "2e-5",
                                           "--out", "ce_model_fr1_co"], {}),
            ("France co-training: score CE v1", ["score_ce.py", "--model", "ce_model_fr1_co", "--sets", "test",
                                                 "--country", "France", "--suffix", "_fr1_co"], {}),
            ("France co-training: stage 2", ["stage2.py", "--predict", "--ce-override", "ce_test_fr1_co.npy,ce_test_v2_fr_co.npy",
                                             "--override-sfx", ",_v2", "--out-dir", "output_fr_co"],
             {"ER_OVERRIDE_PROBS": "test_probs_stage2_co.npy"}),
        ]
        fr_probs = "test_probs_stage2_co.npy"
    s += [
        ("France ensemble", ["ensemble.py", b_fr_final, "--their-col", "p_final", "--out-dir", "output_ens_fr",
                             "--ours-probs", fr_probs], {}),
        # record-side stage 2 (US / India part of the final file)
        ("stage 2 + record-side features", ["stage2.py"], TS),
        ("ensemble weight + rule (record-side)", ["compare_ensemble.py", a.b_val, "--ours", "part3_stage2_ts.parquet",
                                                  "--col", "q", "--out", "ensemble_decision_ts.json"], {}),
        ("predict stage 2 (record-side)", ["stage2.py", "--predict", "--ce-override", "ce_test_fr1_r2.npy,ce_test_v2_fr_r2.npy",
                                           "--override-sfx", ",_v2", "--out-dir", "output_ts"],
         {**TS, "ER_OVERRIDE_PROBS": "test_probs_stage2_ts_r2.npy"}),
        ("ensemble (record-side)", ["ensemble.py", b_fr_final, "--their-col", "p_final", "--decision",
                                    "ensemble_decision_ts.json", "--ours-probs", "test_probs_stage2_ts_r2.npy",
                                    "--out-dir", "output_ens_ts"], {}),
        ("merge by country", ["merge_by_country.py", "output_ens_ts", "output_ens_fr", "--b-countries", "auto",
                              "--out-dir", "output_mix"], {}),
        ("name-less record rule", ["brand_rule.py", "test", "--base-out", "output_mix", "--out-dir", "output",
                                   "--a", "0.5", "--m", "0.2", "--hn-first"], {}),
    ]
    return s


def main(a):
    # Feature set, cross-encoders and support features used by the final pipeline A.
    os.environ.setdefault("ER_REL_FAMILY", "1")
    os.environ.setdefault("ER_CE_SUFFIXES", ",_v2")
    os.environ.setdefault("ER_S2_SUPPORT", "1")
    all_stages = stages(a)
    if a.list:
        for i, (title, args, env) in enumerate(all_stages):
            print(f"{i:3d}  {title:40s} {' '.join(args)} {env or ''}")
        return
    last = a.to_stage if a.to_stage is not None else len(all_stages) - 1
    for i, (title, args, env) in enumerate(all_stages):
        if i < a.from_stage or i > last:
            continue
        t = time.time()
        print(f"\n=== [{i}] {title} ===", flush=True)
        subprocess.run([sys.executable, *args], check=True, env={**os.environ, **env})
        print(f"=== [{i}] {title} done in {time.time() - t:.0f}s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-val", required=True, help="pipeline B validation export (s1_id, t_id, p_final, label)")
    ap.add_argument("--b-test", required=True, help="pipeline B test export (source1_entity_id, candidate_entity_id, p_final)")
    ap.add_argument("--b-test-fr", required=True, help="pipeline B test export after its France self-training")
    ap.add_argument("--b-test-fr-final", default=None, help="pipeline B latest France-adapted export (final ensemble)")
    ap.add_argument("--cotrain", action="store_true", help="add the France co-training round")
    ap.add_argument("--list", action="store_true", help="print the stages and exit")
    ap.add_argument("--from-stage", type=int, default=0)
    ap.add_argument("--to-stage", type=int, default=None)
    main(ap.parse_args())
