"""Tokenisation alignment between UD and mBERT (Q10 – Q13)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import conllu

PAD_LABEL = "<pad>"
PAD_ID = -100
MBERT_CHECKPOINT = "bert-base-multilingual-cased"
MBERT_MAX_LEN = 512


# ---------------------------------------------------------------- Q10
def normalize_ud_sentence(sentence) -> tuple[list[str], list[str]]:
    """Apply principle #1.

    Walk through a parsed conllu sentence and produce a (tokens, labels)
    pair where multiword tokens are kept as a single token and their label
    is the '+'.join of the labels of the syntactic words they cover.
    Tokens with internal spaces are stripped of those spaces (cf. Q6).
    Empty nodes (decimal ids used for ellipses) are ignored.
    """
    tokens: list[str] = []
    labels: list[str] = []

    # index syntactic words by their integer id, so we can look up the
    # constituents of a multiword token by range.
    words_by_id = {tok["id"]: tok for tok in sentence
                   if isinstance(tok["id"], int)}

    skip_until: int | None = None  # ids covered by a pending multiword token

    for tok in sentence:
        tid = tok["id"]

        # empty node (e.g. id == (4, '.', 1)) — never has a UPOS, skip.
        if isinstance(tid, tuple) and tid[1] == ".":
            continue

        # multiword token line, e.g. id == (4, '-', 5)
        if isinstance(tid, tuple) and tid[1] == "-":
            start, end = tid[0], tid[2]
            pieces = [words_by_id[i] for i in range(start, end + 1)
                      if i in words_by_id]
            merged_label = "+".join(p["upos"] for p in pieces)
            form = tok["form"].replace(" ", "")
            tokens.append(form)
            labels.append(merged_label)
            skip_until = end
            continue

        # syntactic word line
        if isinstance(tid, int):
            if skip_until is not None and tid <= skip_until:
                continue  # already accounted for by the multiword token
            skip_until = None
            form = tok["form"].replace(" ", "")
            tokens.append(form)
            labels.append(tok["upos"])

    return tokens, labels


# ---------------------------------------------------------------- Q11
def align_labels_with_mbert(
    tokenizer,
    batch_tokens: list[list[str]],
    batch_labels: list[list[str]],
    max_length: int = MBERT_MAX_LEN,
):
    """Apply principle #2.

    Returns the HuggingFace BatchEncoding with an extra `labels` field:
    one label per subtoken, with ``PAD_LABEL`` for continuations,
    specials ([CLS], [SEP]) and padding.
    """
    enc = tokenizer(
        batch_tokens,
        is_split_into_words=True,
        return_offsets_mapping=True,
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    new_labels: list[list[str]] = []
    for i, offsets in enumerate(enc["offset_mapping"]):
        word_ids = enc.word_ids(batch_index=i)
        word_labels = batch_labels[i]
        out: list[str] = []
        for (start, end), wid in zip(offsets, word_ids):
            if wid is None:
                # special token ([CLS], [SEP]) or padding
                out.append(PAD_LABEL)
            elif start != 0:
                # continuation subtoken
                out.append(PAD_LABEL)
            else:
                # first subtoken of a UD word
                out.append(word_labels[wid])
        new_labels.append(out)

    enc["labels"] = new_labels
    return enc


# ---------------------------------------------------------------- Q13
def build_label_vocabulary(label_streams: Iterable[Iterable[str]]) -> dict[str, int]:
    """Collect every label seen in the corpus and assign it an integer id.

    PAD_LABEL is *not* part of the vocabulary: it is encoded as PAD_ID
    (= -100) so that PyTorch's CrossEntropyLoss ignores it.
    """
    seen: set[str] = set()
    for stream in label_streams:
        for lab in stream:
            if lab != PAD_LABEL:
                seen.add(lab)
    # deterministic ordering: alphabetical, but put simple UPOS tags
    # before the composite ADP+DET-style ones.
    sorted_labels = sorted(seen, key=lambda l: (l.count("+"), l))
    return {lab: i for i, lab in enumerate(sorted_labels)}


def encode_labels(
    batch_labels: list[list[str]], label2id: dict[str, int]
) -> list[list[int]]:
    """Encode a batch of label sequences as integers, mapping PAD_LABEL to PAD_ID."""
    return [[PAD_ID if lab == PAD_LABEL else label2id[lab] for lab in seq]
            for seq in batch_labels]


# ---------------------------------------------------------------- helpers
def load_conllu(filename: str | Path):
    with open(filename, "rt", encoding="utf-8") as f:
        return conllu.parse(f.read())


def normalize_corpus(filename: str | Path):
    """Yield (tokens, labels) per sentence with Q10 normalisation applied."""
    for sent in load_conllu(filename):
        toks, labs = normalize_ud_sentence(sent)
        if toks:  # skip empty sentences (e.g. all empty nodes)
            yield toks, labs
