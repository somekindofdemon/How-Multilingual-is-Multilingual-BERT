"""Fine-tune mBERT on French Sequoia (Q14 – Q16)."""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

from align import MBERT_CHECKPOINT
from pipeline import (
    UD_ROOT,
    build_shared_label_vocabulary,
    build_split_datasets,
    train_one_language,
)

OUT_DIR = Path("/Users/zhangyawen/Desktop/llm/lab5/outputs/runs/french")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    prefix = "UD_French-Sequoia/fr_sequoia"

    # Build vocab from this single language for now; the §3 driver will
    # rebuild a shared vocabulary across all 5 languages.
    label2id = build_shared_label_vocabulary([prefix])
    print(f"Label vocabulary ({len(label2id)} labels):")
    for lab, i in label2id.items():
        print(f"  {lab:14s} -> {i}")

    tokenizer = AutoTokenizer.from_pretrained(MBERT_CHECKPOINT)
    splits = build_split_datasets(prefix, tokenizer, label2id)
    for name, ds in splits.items():
        print(f"  {name:5s}: {len(ds):6d} sentences")

    result = train_one_language(
        splits,
        label2id,
        output_dir=OUT_DIR,
        epochs=3,
        batch_size=8,
        learning_rate=2e-5,
    )

    print("\n=== French (Sequoia) results ===")
    print(f"dev  accuracy : {result['dev_accuracy']:.4f}")
    print(f"test accuracy : {result['test_accuracy']:.4f}")

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump({
            "language": "fr",
            "prefix": prefix,
            "label2id": label2id,
            "dev_accuracy": result["dev_accuracy"],
            "test_accuracy": result["test_accuracy"],
        }, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
