"""Quick gap analysis for rule-based classifier on a review dataset.

Usage:
    python dataset_gap_analysis.py --csv Hotel_Reviews.csv --text-column Negative_Review --limit 100000
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

import pandas as pd

from classifier import classify_complaint, load_knowledge_base


STOPWORDS = {
    "the", "and", "was", "were", "for", "with", "that", "this", "have", "had",
    "not", "but", "our", "from", "they", "you", "all", "there", "very", "just",
    "when", "would", "could", "hotel", "room", "rooms", "staff", "no", "it",
    "is", "to", "of", "in", "on", "at", "a", "an", "my", "we", "i", "as", "be",
    "so", "if", "or", "are", "too", "by", "after", "before", "into", "than",
    "them", "me", "us", "did", "do", "does", "done", "been", "because", "about",
    "more", "again", "only", "also", "really", "much",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rule-based classifier gap analysis")
    parser.add_argument("--csv", default="Hotel_Reviews.csv", help="Input CSV path")
    parser.add_argument("--kb", default="improved_knowledge_base.json", help="Knowledge base JSON path")
    parser.add_argument("--text-column", default="Negative_Review", help="Text column to classify")
    parser.add_argument("--limit", type=int, default=100000, help="Row limit for faster analysis")
    parser.add_argument("--skip-value", default="No Negative", help="Rows with this exact text are skipped")
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.csv, usecols=[args.text_column])
    if args.limit > 0:
        df = df.head(args.limit)

    kb = load_knowledge_base(args.kb)
    texts = []
    for raw in df[args.text_column].astype(str):
        text = raw.strip()
        if not text:
            continue
        if text.lower() == args.skip_value.strip().lower():
            continue
        texts.append(text)

    matched_count = 0
    multi_count = 0
    category_counter: Counter[str] = Counter()
    rule_counter: Counter[str] = Counter()
    unmatched_texts: list[str] = []
    bucket_counter: Counter[str] = Counter()

    for text in texts:
        result = classify_complaint(text, kb)
        matched_categories = result["matched_categories"]
        if matched_categories:
            matched_count += 1
            if len(matched_categories) > 1:
                multi_count += 1
            category_counter.update(matched_categories)
            rule_counter.update(result["matched_rules"])
            continue

        unmatched_texts.append(text)
        has_obj = bool(result["matched_objects"])
        has_issue = bool(result["matched_issues"])
        if not has_obj and not has_issue:
            bucket_counter["no_object_no_issue"] += 1
        elif has_obj and not has_issue:
            bucket_counter["object_only"] += 1
        elif not has_obj and has_issue:
            bucket_counter["issue_only"] += 1
        else:
            bucket_counter["rules_missing"] += 1

    unmatched_tokens: Counter[str] = Counter()
    unmatched_bigrams: Counter[str] = Counter()
    for text in unmatched_texts[:20000]:
        words = tokenize(text)
        filtered = [w for w in words if len(w) >= 4 and w not in STOPWORDS]
        unmatched_tokens.update(filtered)
        unmatched_bigrams.update(
            f"{filtered[i]} {filtered[i + 1]}" for i in range(len(filtered) - 1)
        )

    total = len(texts)
    coverage = (matched_count / total * 100) if total else 0.0
    multi_rate = (multi_count / total * 100) if total else 0.0

    print("=== RULE-BASED GAP ANALYSIS ===")
    print(f"Rows analyzed: {total}")
    print(f"Coverage: {coverage:.2f}%")
    print(f"Unmatched: {total - matched_count} ({100 - coverage:.2f}%)")
    print(f"Multi-label rate: {multi_rate:.2f}%")
    print()
    print("Top matched categories:")
    for category, count in category_counter.most_common(10):
        print(f"  - {category}: {count}")
    print()
    print("Unmatched buckets:")
    for name, count in bucket_counter.items():
        print(f"  - {name}: {count}")
    print()
    print("Top unmatched tokens (candidate lexicon expansions):")
    for token, count in unmatched_tokens.most_common(30):
        print(f"  - {token}: {count}")
    print()
    print("Top unmatched bigrams (candidate phrase rules):")
    for phrase, count in unmatched_bigrams.most_common(25):
        print(f"  - {phrase}: {count}")
    print()
    print("Most activated rules:")
    for rule_id, count in rule_counter.most_common(15):
        print(f"  - {rule_id}: {count}")


if __name__ == "__main__":
    main()
