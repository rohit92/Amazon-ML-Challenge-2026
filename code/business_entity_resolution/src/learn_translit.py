"""Step 0: learn a native-script -> English word dictionary from the TRAINING matches only.

In every training link whose S2/S3 name is in an Indic script, that name is a word-by-word
transliteration of the English S1 name (the word counts agree for 100% of the 551k such links),
e.g. "पायोनियर टेक प्राइवेट लिमिटेड" = "Pioneer Tech Private Limited". Aligning the words by
position gives a dictionary (~1.3k words covering ~95% of native-script name words in test).
normalize.py uses it to turn those names back into English before any matching.

Output: <WORK_DIR>/translit.json   Usage: python learn_translit.py
"""
import collections
import json
import re

from unidecode import unidecode

import config
from evaluate import load_ground_truth_pairs
from normalize import is_non_latin, native_tokens
from preprocess import read_source

MIN_COUNT = 2
_ENG = re.compile(r"[a-z0-9]+")


def main():
    s1 = read_source("train", 1).set_index("id")["name"]
    t = {}
    for src in (2, 3):
        d = read_source("train", src)
        d = d[d["name"].map(is_non_latin)]
        t.update(zip(d["id"], d["name"]))
    gt = load_ground_truth_pairs()
    gt = gt[gt["t_id"].isin(t.keys())]
    counts = collections.defaultdict(collections.Counter)
    aligned = 0
    for s1_id, t_id in zip(gt["s1_id"], gt["t_id"]):
        eng = _ENG.findall(unidecode(s1[s1_id]).lower())
        nat = native_tokens(t[t_id])
        if len(eng) == len(nat):
            aligned += 1
            for n, e in zip(nat, eng):
                if not n.isascii():
                    counts[n][e] += 1
    # most frequent English spelling per native word (jai/jay, shri/shree/sri: any is close enough)
    table = {n: c.most_common(1)[0][0] for n, c in counts.items() if c.most_common(1)[0][1] >= MIN_COUNT}
    path = config.WORK_DIR / "translit.json"
    path.write_text(json.dumps(table, ensure_ascii=False, indent=0))
    print(f"{len(gt):,} native-script links, {aligned / max(len(gt), 1):.1%} word-aligned, "
          f"{len(table):,} dictionary words -> {path}")


if __name__ == "__main__":
    main()
