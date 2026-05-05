"""Create a 500-row labeling sample from the hotel reviews dataset.

The output is designed for building a small gold set. It includes rule-based
suggestions, but keeps gold_labels separate so evaluation does not become
circular.

Usage:
    python create_labeling_sample.py --csv Hotel_Reviews.csv --output labeling_sample_500.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from classifier import classify_complaint, load_knowledge_base


RANDOM_STATE = 42
CATEGORIES = [
    "housekeeping",
    "maintenance",
    "staff",
    "noise",
    "food",
    "wifi",
    "billing",
    "reservation",
    "comfort",
    "other",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a labeling sample")
    parser.add_argument("--csv", default="Hotel_Reviews.csv", help="Input CSV path")
    parser.add_argument("--kb", default="improved_knowledge_base.json", help="Knowledge base JSON path")
    parser.add_argument("--output", default="labeling_sample_500.csv", help="Output CSV path")
    parser.add_argument("--n", type=int, default=500, help="Total sample size")
    parser.add_argument("--scan-limit", type=int, default=120000, help="Rows to scan before sampling")
    return parser.parse_args()


def clean_review(text: str) -> str:
    return " ".join(str(text).strip().split())


def sample_group(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed)


def main() -> None:
    args = parse_args()
    kb = load_knowledge_base(args.kb)

    usecols = [
        "Hotel_Name",
        "Review_Date",
        "Reviewer_Score",
        "Negative_Review",
        "Positive_Review",
        "Tags",
    ]
    available = pd.read_csv(args.csv, nrows=0).columns
    usecols = [col for col in usecols if col in available]

    df = pd.read_csv(args.csv, usecols=usecols)
    if args.scan_limit > 0:
        df = df.head(args.scan_limit)

    df["review_text"] = df["Negative_Review"].map(clean_review)
    df = df[df["review_text"].str.lower() != "no negative"]
    df = df[df["review_text"].str.len() > 20].copy()
    df = df.drop_duplicates(subset=["review_text"])

    records = []
    for idx, row in df.iterrows():
        result = classify_complaint(row["review_text"], kb)
        labels = result["matched_categories"]
        records.append(
            {
                "source_row_id": idx,
                "review_text": row["review_text"],
                "rule_suggestion": ", ".join(labels) if labels else "other",
                "rule_final_category": result["final_category"],
                "rule_confidence": max(result["scores"].values()) if result["scores"] else 0.0,
                "matched_rules": ", ".join(result["matched_rules"]),
                "num_rule_labels": len(labels),
                "gold_labels": "",
                "label_notes": "",
                "Hotel_Name": row.get("Hotel_Name", ""),
                "Review_Date": row.get("Review_Date", ""),
                "Reviewer_Score": row.get("Reviewer_Score", ""),
                "Tags": row.get("Tags", ""),
            }
        )

    labeled = pd.DataFrame(records)

    per_category_target = 30
    selected_parts = []
    used_indices: set[int] = set()

    for category in CATEGORIES:
        if category == "other":
            category_df = labeled[labeled["rule_suggestion"] == "other"]
        else:
            category_df = labeled[labeled["rule_suggestion"].str.contains(category, regex=False)]
        category_df = category_df[~category_df.index.isin(used_indices)]
        part = sample_group(category_df, per_category_target, RANDOM_STATE + len(selected_parts))
        selected_parts.append(part)
        used_indices.update(part.index)

    selected = pd.concat(selected_parts, ignore_index=False) if selected_parts else pd.DataFrame()

    remaining_n = max(0, args.n - len(selected))
    remaining_pool = labeled[~labeled.index.isin(used_indices)]
    if remaining_n:
        # Prefer uncertain and unmatched cases because they are most useful for error analysis.
        remaining_pool = remaining_pool.sort_values(
            ["rule_suggestion", "rule_confidence"],
            ascending=[False, True],
        )
        selected = pd.concat(
            [selected, sample_group(remaining_pool, remaining_n, RANDOM_STATE + 99)],
            ignore_index=False,
        )

    selected = selected.sample(frac=1, random_state=RANDOM_STATE).head(args.n).reset_index(drop=True)
    selected.insert(0, "sample_id", [f"S{i:03d}" for i in range(1, len(selected) + 1)])

    output_path = Path(args.output)
    selected.to_csv(output_path, index=False)
    print(f"Wrote {len(selected)} rows to {output_path}")
    print("Fill gold_labels with comma-separated labels from:")
    print(", ".join(CATEGORIES))


if __name__ == "__main__":
    main()
