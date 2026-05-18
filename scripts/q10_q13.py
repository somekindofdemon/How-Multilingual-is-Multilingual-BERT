"""Sanity-check & demo for Q10–Q13.

* Q10 — normalise UD sentences (merge multiword tokens).
* Q11 — align mBERT subtokens with PoS labels using offset_mapping.
* Q12 — measure truncation frequency on the 5 treebanks.
* Q13 — encode labels as integers, with PAD_LABEL → -100.

Prints a few aligned examples in the format of Table 1 of the lab.
"""
from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

from align import (
    MBERT_CHECKPOINT,
    MBERT_MAX_LEN,
    PAD_ID,
    PAD_LABEL,
    align_labels_with_mbert,
    build_label_vocabulary,
    encode_labels,
    load_conllu,
    normalize_corpus,
    normalize_ud_sentence,
)

UD_ROOT = Path(
    "/Users/zhangyawen/Desktop/llm/lab5/Universal Dependencies 2/"
    "ud-treebanks-v2.18"
)
TREEBANKS = {
    "fr_sequoia": "UD_French-Sequoia/fr_sequoia",
    "en_gum": "UD_English-GUM/en_gum",
    "zh_gsdsimp": "UD_Chinese-GSDSimp/zh_gsdsimp",
    "ko_kaist": "UD_Korean-Kaist/ko_kaist",
    "ar_padt": "UD_Arabic-PADT/ar_padt",
}
SPLITS = ("train", "dev", "test")


def pad(seq, n=12):
    return [f"{str(x):>{n}}" for x in seq]


def show_alignment(raw_tokens, raw_labels, enc, tokenizer, label2id, idx=0):
    print("\n" + "=" * 80)
    print("Raw sentence:      ", " ".join(raw_tokens))
    print("Number of UD tokens:", len(raw_tokens))
    subtokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][idx])
    sub_labels = enc["labels"][idx]
    sub_label_ids = encode_labels([sub_labels], label2id)[0]

    # Only print non-padding (i.e. up to the last [SEP]).
    try:
        sep_pos = subtokens.index("[SEP]")
    except ValueError:
        sep_pos = len(subtokens) - 1
    n = sep_pos + 1

    rows = list(zip(subtokens[:n], sub_labels[:n], sub_label_ids[:n]))
    head = ["subtoken", "label", "id"]
    print(" | ".join(f"{h:>12}" for h in head))
    print("-" * 44)
    for st, lab, lid in rows:
        print(f"{st:>12} | {lab:>12} | {lid:>12}")


def main():
    tokenizer = AutoTokenizer.from_pretrained(MBERT_CHECKPOINT)

    # -------- Q10 demo : show normalised Sequoia sentence containing "au"
    sequoia_test = UD_ROOT / "UD_French-Sequoia/fr_sequoia-ud-test.conllu"
    sentences = load_conllu(sequoia_test)
    demo_sents = []
    for s in sentences:
        toks, labs = normalize_ud_sentence(s)
        if any(t.lower() in {"au", "aux", "du", "des"} for t in toks):
            demo_sents.append((toks, labs))
            if len(demo_sents) >= 3:
                break

    print("=" * 80)
    print("Q10 — multiword-token merging (a few French examples)")
    for toks, labs in demo_sents:
        print()
        print("tokens :", " ".join(toks))
        print("labels :", " ".join(labs))

    # -------- Build label vocabulary (Q13) from Sequoia train + test
    print("\n" + "=" * 80)
    print("Q13 — building label vocabulary from Sequoia train+dev+test")
    all_labels = []
    for sp in SPLITS:
        for toks, labs in normalize_corpus(
            UD_ROOT / f"UD_French-Sequoia/fr_sequoia-ud-{sp}.conllu"
        ):
            all_labels.append(labs)
    label2id = build_label_vocabulary(all_labels)
    print(f"#distinct non-pad labels : {len(label2id)}")
    for lab, i in label2id.items():
        print(f"  {lab:12s} -> {i}")
    print(f"  {PAD_LABEL:12s} -> {PAD_ID}  (encoded by hand, ignored by loss)")

    # -------- Q11 demo : full alignment table on a small batch
    print("\n" + "=" * 80)
    print("Q11 — mBERT alignment, three Sequoia test sentences")
    batch_tokens, batch_labels = zip(*demo_sents)
    enc = align_labels_with_mbert(
        tokenizer, list(batch_tokens), list(batch_labels)
    )
    for i in range(len(batch_tokens)):
        show_alignment(batch_tokens[i], batch_labels[i], enc, tokenizer,
                       label2id, idx=i)

    # -------- Reproduce Table 1 of the lab
    print("\n" + "=" * 80)
    print("Reproducing Table 1 of the lab handout (manual sentence)")
    raw = ["Revenons-en", "aux", "choses", "essentielles", "."]
    # simulate UD output of normalize_ud_sentence (post merge):
    ud_tokens = ["Revenons", "-en", "aux", "choses", "essentielles", "."]
    ud_labels = ["VERB", "PRON", "ADP+DET", "NOUN", "ADJ", "PUNCT"]
    print("UD updated tokens :", ud_tokens)
    print("UD updated labels :", ud_labels)
    enc2 = align_labels_with_mbert(tokenizer, [ud_tokens], [ud_labels])
    subtokens = tokenizer.convert_ids_to_tokens(enc2["input_ids"][0])
    sub_labels = enc2["labels"][0]
    try:
        sep_pos = subtokens.index("[SEP]")
    except ValueError:
        sep_pos = len(subtokens) - 1
    n = sep_pos + 1
    print("mBERT subtokens   :", subtokens[:n])
    print("Aligned labels    :", sub_labels[:n])
    print("Encoded as ints   :",
          encode_labels([sub_labels], label2id)[0][:n])

    # -------- Q12 : truncation statistics on the 5 treebanks
    print("\n" + "=" * 80)
    print("Q12 — truncation statistics (max_length = 512 subword tokens)")
    header = f"{'treebank':<12} {'split':<6} {'#sent':>7} {'#trunc':>7} {'%':>6} {'max_len':>8}"
    print(header)
    print("-" * len(header))
    for name, prefix in TREEBANKS.items():
        for split in SPLITS:
            path = UD_ROOT / f"{prefix}-ud-{split}.conllu"
            n_sent = 0
            n_trunc = 0
            max_len = 0
            for toks, _labs in normalize_corpus(path):
                ids = tokenizer(
                    toks,
                    is_split_into_words=True,
                    truncation=False,
                    add_special_tokens=True,
                )["input_ids"]
                L = len(ids)
                max_len = max(max_len, L)
                n_sent += 1
                if L > MBERT_MAX_LEN:
                    n_trunc += 1
            pct = 100 * n_trunc / max(n_sent, 1)
            print(f"{name:<12} {split:<6} {n_sent:>7d} {n_trunc:>7d}"
                  f" {pct:>5.2f}% {max_len:>8d}")


if __name__ == "__main__":
    main()
