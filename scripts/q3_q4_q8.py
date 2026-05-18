"""Run analyses for Q3 (label distribution), Q4 (multiword tokens) and Q8 (tokenization)."""
from collections import Counter
from pathlib import Path

import conllu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEQUOIA_TEST = Path(
    "/Users/zhangyawen/Desktop/llm/lab5/Universal Dependencies 2/"
    "ud-treebanks-v2.18/UD_French-Sequoia/fr_sequoia-ud-test.conllu"
)
OUT_DIR = Path("/Users/zhangyawen/Desktop/llm/lab5/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_sentences(filename):
    with open(filename, "rt", encoding="utf-8") as f:
        return conllu.parse(f.read())


sentences = load_sentences(SEQUOIA_TEST)
print(f"#sentences in Sequoia test: {len(sentences)}")

# ---------- Q3 : label distribution ----------
label_counter = Counter()
total_tokens = 0
for sent in sentences:
    for tok in sent:
        # exclude multiword tokens (their id is a tuple) — only count real "words"
        if isinstance(tok["id"], int):
            label_counter[tok["upos"]] += 1
            total_tokens += 1

print("\n=== Q3 : UPOS distribution on Sequoia test ===")
print(f"total word-level tokens: {total_tokens}")
for label, count in label_counter.most_common():
    print(f"  {label:8s} {count:5d}  ({100*count/total_tokens:5.2f}%)")

labels_sorted = [l for l, _ in label_counter.most_common()]
counts_sorted = [label_counter[l] for l in labels_sorted]
plt.figure(figsize=(10, 4))
plt.bar(labels_sorted, counts_sorted, color="steelblue")
plt.xticks(rotation=45, ha="right")
plt.ylabel("# tokens")
plt.title("UPOS distribution — Sequoia test set")
plt.tight_layout()
plt.savefig(OUT_DIR / "q3_label_distribution.png", dpi=120)
print(f"saved figure to {OUT_DIR/'q3_label_distribution.png'}")

# ---------- Q4 : multiword tokens ----------
print("\n=== Q4 : multiword tokens on Sequoia test ===")
mwt_counter = Counter()
examples = []
for sent in sentences:
    for tok in sent:
        if isinstance(tok["id"], tuple):  # multiword token (range id like (4, '-', 5))
            mwt_counter[tok["form"]] += 1
            if len(examples) < 8:
                # find the words that compose it
                start, _, end = tok["id"]
                pieces = [t for t in sent if isinstance(t["id"], int) and start <= t["id"] <= end]
                examples.append(
                    (tok["form"], [(p["form"], p["upos"]) for p in pieces])
                )

print(f"total #multiword tokens (occurrences): {sum(mwt_counter.values())}")
print(f"distinct forms: {len(mwt_counter)}")
print("most frequent forms:")
for form, c in mwt_counter.most_common(15):
    print(f"  {form:10s} {c}")
print("\nExamples of decomposition:")
for form, pieces in examples:
    pretty = " + ".join(f"{w}/{t}" for w, t in pieces)
    print(f"  {form:10s} -> {pretty}")

# ---------- Q6 quick check : tokens containing spaces ----------
print("\n=== Q6 : tokens containing spaces ===")
space_tokens = Counter()
for sent in sentences:
    for tok in sent:
        if " " in tok["form"]:
            space_tokens[tok["form"]] += 1
print(f"#token forms with embedded space: {len(space_tokens)}")
for form, c in space_tokens.most_common(10):
    print(f"  {repr(form)} : {c}")

# ---------- Q8 : tokenizations of the French sentence ----------
print("\n=== Q8 : mBERT tokenization ===")
from transformers import AutoTokenizer

sentence = ("Pouvez-vous donner les mêmes garanties au sein de "
            "l'Union Européene")
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
mbert_toks = tokenizer.tokenize(sentence)
print(f"raw sentence : {sentence}")
print(f"mBERT tokenization ({len(mbert_toks)} tokens):")
print("  " + " ".join(mbert_toks))

# UD-style tokenization : load any French sentence from sequoia containing
# the same patterns to illustrate (we hard-code the expected splitting).
ud_tokenization = ("Pouvez -vous donner les mêmes garanties à le sein "
                   "de l' Union Européene").split()
print(f"UD-style tokenization ({len(ud_tokenization)} tokens):")
print("  " + " ".join(ud_tokenization))
