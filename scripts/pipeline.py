"""Language-agnostic training pipeline for mBERT PoS tagging.

Provides:
    build_dataset(paths, tokenizer, label2id)             — Q14
    build_split_datasets(prefix, tokenizer, label2id)     — Q15
    train_one_language(splits, label2id, ...)             — Q16

The same `train_one_language` will be used in §3 to train and evaluate
the 25 (language A, language B) combinations.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from align import (
    MBERT_CHECKPOINT,
    MBERT_MAX_LEN,
    PAD_ID,
    PAD_LABEL,
    align_labels_with_mbert,
    build_label_vocabulary,
    encode_labels,
    normalize_corpus,
)


UD_ROOT = Path(
    "/Users/zhangyawen/Desktop/llm/lab5/Universal Dependencies 2/"
    "ud-treebanks-v2.18"
)
SPLITS = ("train", "dev", "test")


# --------------------------------------------------------------- Q14
def build_dataset(
    paths: Sequence[Path],
    tokenizer,
    label2id: dict[str, int],
    max_length: int = MBERT_MAX_LEN,
    cap: int | None = None,
    seed: int = 42,
) -> Dataset:
    """Return a HuggingFace Dataset for one or more conllu files.

    Each record is a dict with the three keys mBERT expects:
    ``input_ids``, ``attention_mask`` and ``labels``.

    If ``cap`` is given, randomly subsample at most ``cap`` sentences
    from the concatenated corpora with ``seed`` (fixed for
    reproducibility — treebanks are often sorted by genre/date, so a
    random sample is fairer than taking the first ``cap``).

    Labels not present in ``label2id`` (i.e. composite labels that only
    appear in another language's split) are mapped to PAD_ID so the
    classification head never has to predict them.
    """
    sentences = []
    for path in paths:
        for tokens, str_labels in normalize_corpus(path):
            sentences.append((tokens, str_labels))

    if cap is not None and len(sentences) > cap:
        rng = random.Random(seed)
        sentences = rng.sample(sentences, cap)

    records = []
    for tokens, str_labels in sentences:
        enc = align_labels_with_mbert(
            tokenizer, [tokens], [str_labels], max_length=max_length
        )
        int_labels = [
            label2id[lab] if lab in label2id else PAD_ID
            for lab in enc["labels"][0]
        ]
        records.append({
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "labels": int_labels,
        })
    return Dataset.from_list(records)


# --------------------------------------------------------------- Q15
def build_split_datasets(
    prefix: str,
    tokenizer,
    label2id: dict[str, int],
    train_cap: int | None = None,
    seed: int = 42,
) -> dict[str, Dataset]:
    """Build train/dev/test datasets for one treebank.

    ``prefix`` is e.g. ``"UD_French-Sequoia/fr_sequoia"``. Only the
    training set is capped — dev / test are always kept whole.
    """
    out = {}
    for split in SPLITS:
        path = UD_ROOT / f"{prefix}-ud-{split}.conllu"
        cap = train_cap if split == "train" else None
        out[split] = build_dataset([path], tokenizer, label2id,
                                   cap=cap, seed=seed)
    return out


# ---------------------------------------------------- label vocabulary
def build_shared_label_vocabulary(prefixes: Iterable[str]) -> dict[str, int]:
    """Union of labels over a set of treebanks (used in §3)."""
    streams = []
    for prefix in prefixes:
        for split in SPLITS:
            path = UD_ROOT / f"{prefix}-ud-{split}.conllu"
            for _toks, labs in normalize_corpus(path):
                streams.append(labs)
    return build_label_vocabulary(streams)


# --------------------------------------------------------------- Q16
def make_compute_metrics():
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        mask = labels != PAD_ID
        correct = (preds[mask] == labels[mask]).sum()
        total = mask.sum()
        return {"accuracy": float(correct) / float(total) if total else 0.0}
    return compute_metrics


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_one_language(
    splits: dict[str, Dataset],
    label2id: dict[str, int],
    output_dir: str | Path,
    *,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
):
    """Fine-tune mBERT on ``splits['train']`` and evaluate on ``splits['test']``.

    Returns a dict containing dev/test accuracy and the trained Trainer.
    """
    id2label = {i: lab for lab, i in label2id.items()}
    tokenizer = AutoTokenizer.from_pretrained(MBERT_CHECKPOINT)
    model = AutoModelForTokenClassification.from_pretrained(
        MBERT_CHECKPOINT,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    device = _pick_device()
    use_fp16 = device == "cuda"

    args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        logging_dir=str(Path(output_dir) / "logs"),
        logging_steps=50,
        seed=seed,
        report_to="none",
        fp16=use_fp16,
        # On Apple MPS, fp16 is unstable; keep the default fp32.
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=splits["train"],
        eval_dataset=splits["dev"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(
            tokenizer, padding="longest", label_pad_token_id=PAD_ID
        ),
        compute_metrics=make_compute_metrics(),
    )

    trainer.train()

    dev_metrics = trainer.evaluate(splits["dev"])
    test_metrics = trainer.evaluate(splits["test"])

    return {
        "trainer": trainer,
        "dev_accuracy": dev_metrics["eval_accuracy"],
        "test_accuracy": test_metrics["eval_accuracy"],
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
    }


# ----------------------------------------------------- helpers for §3
def evaluate_on(trainer: Trainer, dataset: Dataset) -> float:
    return trainer.evaluate(dataset)["eval_accuracy"]
