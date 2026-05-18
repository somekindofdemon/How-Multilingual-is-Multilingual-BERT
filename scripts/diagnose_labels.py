"""Investigate the 129-label vocabulary before training."""
from collections import Counter

from pipeline import UD_ROOT, build_shared_label_vocabulary
from align import normalize_corpus

LANGUAGES = [
    ("fr", "UD_French-Sequoia/fr_sequoia"),
    ("en", "UD_English-GUM/en_gum"),
    ("zh", "UD_Chinese-GSDSimp/zh_gsdsimp"),
    ("ko", "UD_Korean-Kaist/ko_kaist"),
    ("ar", "UD_Arabic-PADT/ar_padt"),
]


def per_language_label_counts():
    counts: dict[str, Counter] = {}
    for code, prefix in LANGUAGES:
        c = Counter()
        for split in ("train", "dev", "test"):
            for _toks, labs in normalize_corpus(
                UD_ROOT / f"{prefix}-ud-{split}.conllu"
            ):
                c.update(labs)
        counts[code] = c
    return counts


def main():
    label2id = build_shared_label_vocabulary([p for _, p in LANGUAGES])
    print(f"Total labels: {len(label2id)}\n")

    counts = per_language_label_counts()

    # Per-language total tokens
    print("Total tokens per language:")
    for code, c in counts.items():
        print(f"  {code}: {sum(c.values()):>8d}")

    # Simple vs composite
    simple = [l for l in label2id if "+" not in l]
    composite = [l for l in label2id if "+" in l]
    print(f"\nSimple labels  : {len(simple):3d}  -> {sorted(simple)}")
    print(f"Composite labels: {len(composite):3d}")

    # Composite labels per language
    print("\nComposite labels seen per language:")
    for code, c in counts.items():
        comp = {l: n for l, n in c.items() if "+" in l}
        total = sum(c.values())
        comp_total = sum(comp.values())
        print(f"  {code}: {len(comp):3d} composite types, "
              f"{comp_total:>6d} occurrences "
              f"({100*comp_total/total:.2f}% of all tokens)")

    # Which languages share which composites?
    print("\nComposite labels by language overlap:")
    composite_langs = {l: {code for code, c in counts.items() if c.get(l, 0) > 0}
                       for l in composite}
    by_n = Counter(len(langs) for langs in composite_langs.values())
    for n in sorted(by_n):
        print(f"  appears in {n} language(s): {by_n[n]:3d} composites")

    # Top composites per language (show worst cases)
    print("\nTop 5 composite labels per language:")
    for code, c in counts.items():
        comp = sorted(
            ((l, n) for l, n in c.items() if "+" in l),
            key=lambda x: -x[1],
        )[:5]
        if comp:
            print(f"  {code}:")
            for l, n in comp:
                print(f"    {n:>6d}  {l}")

    # Rare composite tail
    print("\nFrequency distribution of composite labels (global):")
    global_counter = Counter()
    for c in counts.values():
        for l, n in c.items():
            if "+" in l:
                global_counter[l] += n
    freq_bins = Counter()
    for l, n in global_counter.items():
        if n == 1: freq_bins["1"] += 1
        elif n <= 5: freq_bins["2-5"] += 1
        elif n <= 50: freq_bins["6-50"] += 1
        elif n <= 500: freq_bins["51-500"] += 1
        else: freq_bins["500+"] += 1
    for k in ("1", "2-5", "6-50", "51-500", "500+"):
        print(f"  global occurrences {k:>7s}: {freq_bins[k]:3d} composite labels")


if __name__ == "__main__":
    main()
