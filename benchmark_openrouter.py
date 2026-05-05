"""Benchmark rule-based, LLM, and hybrid classifiers on HRAST.

The OpenRouter API key is read from OPENROUTER_API_KEY. Do not put API keys in
source code or commit them to the repository.

Examples:
    python benchmark_openrouter.py --sample-size 100
    python benchmark_openrouter.py --sample-size 200 --model openai/gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable

import pandas as pd

from classifier import classify_complaint, load_knowledge_base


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

HRAST_TO_PROJECT = {
    "Clean": "housekeeping",
    "Bathroom/Shower (toilet)": "housekeeping",
    "Facilities/Amenities": "maintenance",
    "Lift": "maintenance",
    "Staff": "staff",
    "Reception-checkin": "reservation",
    "Noise": "noise",
    "Restaurant (dinner)": "food",
    "Breakfast": "food",
    "Bar": "food",
    "Wi-Fi": "wifi",
    "Value for money": "billing",
    "Parking": "billing",
    "Comfort": "comfort",
    "Room": "comfort",
    "Bed": "comfort",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenRouter benchmark on HRAST")
    parser.add_argument("--csv", default="HRAST.csv", help="HRAST CSV path")
    parser.add_argument("--kb", default="improved_knowledge_base.json", help="Knowledge base path")
    parser.add_argument("--sample-size", type=int, default=100, help="Negative rows to evaluate")
    parser.add_argument("--model", default="openai/gpt-4o-mini", help="OpenRouter model id")
    parser.add_argument("--cache", default="openrouter_benchmark_cache.jsonl", help="LLM cache file")
    parser.add_argument("--output", default="openrouter_benchmark_results.csv", help="Prediction output CSV")
    parser.add_argument(
        "--hybrid-threshold",
        type=float,
        default=0.8,
        help="Accept rule output only at or above this confidence; otherwise use LLM",
    )
    parser.add_argument("--sleep", type=float, default=0.2, help="Seconds between API calls")
    return parser.parse_args()


def get_expected_labels(row: pd.Series) -> set[str]:
    labels: set[str] = set()
    for source_col, target_label in HRAST_TO_PROJECT.items():
        try:
            value = int(row[source_col])
        except Exception:
            value = 0
        if value == 1:
            labels.add(target_label)
    return labels or {"other"}


def build_sample(csv_path: str, sample_size: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["negative"].astype(int) == 1].copy()
    df["expected_labels"] = df.apply(lambda row: ",".join(sorted(get_expected_labels(row))), axis=1)
    return df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)


def parse_label_string(raw: str | Iterable[str]) -> set[str]:
    if isinstance(raw, str):
        parts = [part.strip().lower() for part in raw.split(",")]
    else:
        parts = [str(part).strip().lower() for part in raw]
    labels = {part for part in parts if part in CATEGORIES}
    return labels or {"other"}


def metric_summary(rows: list[dict], pred_col: str) -> dict[str, float]:
    classes = CATEGORIES
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    tn: Counter[str] = Counter()
    exact = 0

    for row in rows:
        expected = parse_label_string(row["expected_labels"])
        predicted = parse_label_string(row[pred_col])
        if expected == predicted:
            exact += 1
        for label in classes:
            in_expected = label in expected
            in_predicted = label in predicted
            if in_expected and in_predicted:
                tp[label] += 1
            elif not in_expected and in_predicted:
                fp[label] += 1
            elif in_expected and not in_predicted:
                fn[label] += 1
            else:
                tn[label] += 1

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    total_tn = sum(tn.values())
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    label_accuracy = (
        (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn)
        if total_tp + total_tn + total_fp + total_fn
        else 0.0
    )
    exact_match = exact / len(rows) if rows else 0.0
    return {
        "exact_match": exact_match,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "micro_label_accuracy": label_accuracy,
    }


def load_cache(cache_path: Path) -> dict[str, dict]:
    if not cache_path.exists():
        return {}
    cache: dict[str, dict] = {}
    for line in cache_path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        cache[item["review"]] = item
    return cache


def append_cache(cache_path: Path, item: dict) -> None:
    with cache_path.open("a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def classify_with_openrouter(review: str, model: str, api_key: str) -> dict:
    prompt = f"""
Classify this English hotel review into one or more complaint categories.

Allowed categories:
housekeeping, maintenance, staff, noise, food, wifi, billing, reservation, comfort, other

Rules:
- Return only valid JSON.
- Use "other" only if no complaint category applies.
- Multi-label is allowed.
- Do not invent categories.

Review:
{review}

JSON schema:
{{"labels": ["category"], "rationale": "short reason"}}
""".strip()

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a strict hotel complaint classification system."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 180,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "Hotel Review Classifier Benchmark",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {body}") from exc

    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    labels = sorted(parse_label_string(parsed.get("labels", [])))
    return {
        "labels": labels,
        "rationale": str(parsed.get("rationale", "")),
    }


def main() -> None:
    args = parse_args()
    api_key = "".join(str(os.getenv("OPENROUTER_API_KEY", "")).split())
    kb = load_knowledge_base(args.kb)
    sample = build_sample(args.csv, args.sample_size)
    cache_path = Path(args.cache)
    cache = load_cache(cache_path)
    missing_reviews = [str(row["review"]) for _, row in sample.iterrows() if str(row["review"]) not in cache]
    if missing_reviews and not api_key:
        raise SystemExit(
            "Set OPENROUTER_API_KEY before running this benchmark. "
            f"{len(missing_reviews)} sample(s) are not in the local cache."
        )

    rows: list[dict] = []
    for idx, row in sample.iterrows():
        review = str(row["review"])
        expected_labels = row["expected_labels"]

        rule_result = classify_complaint(review, kb)
        rule_labels = sorted(rule_result["matched_categories"]) or ["other"]
        rule_confidence = max(rule_result["scores"].values()) if rule_result["scores"] else 0.0

        if review in cache:
            llm_item = cache[review]
        else:
            llm_item = classify_with_openrouter(review, args.model, api_key)
            llm_item = {"review": review, **llm_item}
            append_cache(cache_path, llm_item)
            time.sleep(args.sleep)

        llm_labels = sorted(parse_label_string(llm_item["labels"]))
        if rule_labels != ["other"] and rule_confidence >= args.hybrid_threshold:
            hybrid_labels = rule_labels
        else:
            hybrid_labels = llm_labels

        rows.append(
            {
                "row_id": idx,
                "review": review,
                "expected_labels": expected_labels,
                "rule_labels": ",".join(rule_labels),
                "rule_confidence": rule_confidence,
                "llm_labels": ",".join(llm_labels),
                "llm_rationale": llm_item.get("rationale", ""),
                "hybrid_labels": ",".join(hybrid_labels),
            }
        )

    output_df = pd.DataFrame(rows)
    output_df.to_csv(args.output, index=False)

    print(f"Evaluated {len(rows)} HRAST negative reviews with {args.model}")
    print(f"Saved predictions to {args.output}")
    for name, pred_col in [
        ("Rule-based", "rule_labels"),
        ("LLM", "llm_labels"),
        ("Hybrid", "hybrid_labels"),
    ]:
        metrics = metric_summary(rows, pred_col)
        print(f"\n{name}")
        print(f"  Exact Match: {metrics['exact_match'] * 100:.2f}%")
        print(f"  Precision:   {metrics['micro_precision'] * 100:.2f}%")
        print(f"  Recall:      {metrics['micro_recall'] * 100:.2f}%")
        print(f"  F1:          {metrics['micro_f1'] * 100:.2f}%")
        print(f"  Label Acc.:  {metrics['micro_label_accuracy'] * 100:.2f}%")


if __name__ == "__main__":
    main()
