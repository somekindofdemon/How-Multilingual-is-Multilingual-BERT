"""Section 3 — fine-tune one mBERT PoS tagger per language and build
the 5x5 cross-lingual evaluation matrix.

Design decisions (all motivated in answers.md):
    * cap=2000 sentences for *every* training set (seed=42 random sample).
    * dev / test sets are kept whole.
    * one shared label vocabulary built from the union of all 5 languages'
      train+dev+test splits, so the same classification head can be
      evaluated on any test set.
    * identical hyperparameters everywhere (Q20): 3 epochs, lr=2e-5,
      bs=8, weight_decay=0.01, seed=42.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from align import MBERT_CHECKPOINT
from pipeline import (
    UD_ROOT,
    build_shared_label_vocabulary,
    build_split_datasets,
    evaluate_on,
    train_one_language,
)


LANGUAGES = [
    # (short code, treebank prefix)
    ("fr", "UD_French-Sequoia/fr_sequoia"),
    ("en", "UD_English-GUM/en_gum"),
    ("zh", "UD_Chinese-GSDSimp/zh_gsdsimp"),
    ("ko", "UD_Korean-Kaist/ko_kaist"),
    ("ar", "UD_Arabic-PADT/ar_padt"),
]

TRAIN_CAP = 2000
SEED = 42
OUT_ROOT = Path("/Users/zhangyawen/Desktop/llm/lab5/outputs/section3")
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def main():
    prefixes = [p for _, p in LANGUAGES]

    # ----- Shared label vocabulary
    # Restrict to the 17 base UPOS labels for fair cross-lingual comparison.
    # The §2.3 composite labels (ADP+DET for French, the Arabic clitic
    # combinations like ADP+NOUN, etc.) are 108-out-of-112 language-specific,
    # which would put a hard ceiling of ~84% on French->Arabic etc. simply
    # because the French-trained head has never produced those labels.
    # Composite positions are mapped to PAD_ID (-100), ignored by both the
    # loss and the accuracy — this matches Pires et al.'s evaluation setup.
    print("Building shared label vocabulary across 5 languages …")
    full_label2id = build_shared_label_vocabulary(prefixes)
    label2id = {l: i for i, l in enumerate(
        sorted(l for l in full_label2id if "+" not in l)
    )}
    print(f"  {len(full_label2id)} raw labels -> "
          f"{len(label2id)} base UPOS labels used for §3")
    with open(OUT_ROOT / "label2id.json", "w", encoding="utf-8") as f:
        json.dump({
            "used_for_training_and_eval": label2id,
            "composite_labels_dropped": sorted(
                l for l in full_label2id if "+" in l
            ),
        }, f, indent=2, ensure_ascii=False)

    tokenizer = AutoTokenizer.from_pretrained(MBERT_CHECKPOINT)

    # ----- Per-language datasets (cap training only)
    print(f"\nBuilding datasets (train_cap={TRAIN_CAP}, dev/test full) …")
    datasets: dict[str, dict] = {}
    sizes: dict[str, dict[str, int]] = {}
    for code, prefix in LANGUAGES:
        splits = build_split_datasets(
            prefix, tokenizer, label2id,
            train_cap=TRAIN_CAP, seed=SEED,
        )
        datasets[code] = splits
        sizes[code] = {s: len(splits[s]) for s in ("train", "dev", "test")}
        print(f"  {code}: train={sizes[code]['train']:<6d}"
              f" dev={sizes[code]['dev']:<6d}"
              f" test={sizes[code]['test']:<6d}")

    with open(OUT_ROOT / "dataset_sizes.json", "w") as f:
        json.dump(sizes, f, indent=2)

    # ----- Train one model per language; evaluate it on every test set
    matrix: dict[str, dict[str, float]] = {}
    per_language_meta: dict[str, dict] = {}
    for train_code, _ in LANGUAGES:
        print(f"\n{'='*78}\nTraining on {train_code} …\n{'='*78}")
        t0 = time.time()
        result = train_one_language(
            datasets[train_code],
            label2id,
            output_dir=OUT_ROOT / f"runs/{train_code}",
            epochs=3,
            batch_size=8,
            learning_rate=2e-5,
            weight_decay=0.01,
            seed=SEED,
        )
        train_secs = time.time() - t0
        trainer = result["trainer"]

        # Evaluate on every language's test set
        row: dict[str, float] = {}
        for test_code, _ in LANGUAGES:
            acc = evaluate_on(trainer, datasets[test_code]["test"])
            row[test_code] = acc
            print(f"  {train_code} -> {test_code} test acc = {acc:.4f}")
        matrix[train_code] = row

        per_language_meta[train_code] = {
            "train_seconds": train_secs,
            "dev_accuracy_after_3_epochs": result["dev_accuracy"],
            "self_test_accuracy": row[train_code],
        }

        # Free GPU/MPS memory before the next language
        del trainer, result
        import gc; gc.collect()
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----- Persist results
    with open(OUT_ROOT / "matrix.json", "w") as f:
        json.dump({
            "config": {
                "languages": LANGUAGES,
                "train_cap": TRAIN_CAP,
                "seed": SEED,
                "epochs": 3,
                "batch_size": 8,
                "learning_rate": 2e-5,
                "weight_decay": 0.01,
                "checkpoint": MBERT_CHECKPOINT,
            },
            "sizes": sizes,
            "per_language_meta": per_language_meta,
            "matrix": matrix,
            "n_labels": len(label2id),
        }, f, indent=2)

    # ----- Pretty markdown table
    codes = [c for c, _ in LANGUAGES]
    md = ["# 5x5 cross-lingual PoS accuracy matrix\n",
          f"train_cap={TRAIN_CAP}, seed={SEED}, "
          f"identical hyperparameters across languages.\n",
          "Rows = training language, columns = test language. "
          "Diagonal is in-language accuracy.\n"]
    header = "| train \\ test | " + " | ".join(codes) + " |"
    sep = "|" + "---|" * (len(codes) + 1)
    md.append(header)
    md.append(sep)
    for tr in codes:
        row = matrix[tr]
        cells = [f"**{row[te]:.4f}**" if te == tr else f"{row[te]:.4f}"
                 for te in codes]
        md.append(f"| **{tr}** | " + " | ".join(cells) + " |")
    md_table = "\n".join(md)
    print("\n" + md_table)
    with open(OUT_ROOT / "matrix.md", "w") as f:
        f.write(md_table + "\n")

    print(f"\nAll done. Artefacts in {OUT_ROOT}")


if __name__ == "__main__":
    main()
