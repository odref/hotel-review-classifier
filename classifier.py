"""
Rule-Based Hotel Complaint Classifier

Loads a knowledge base (JSON) and classifies free-text hotel complaints
into one or more categories using concept-matching rules with negation
awareness and confidence scoring.

Usage:
    from classifier import load_knowledge_base, classify_complaint

    kb = load_knowledge_base("knowledge_base.json")
    result = classify_complaint("dirty room and rude staff", kb)
"""

import json
import re
import string


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------

def load_knowledge_base(path: str) -> dict:
    """Read the knowledge base JSON and return it as a Python dict."""
    with open(path, "r") as f:
        return json.load(f)


# ------------------------------------------------------------------
# Text preprocessing
# ------------------------------------------------------------------

def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ------------------------------------------------------------------
# Concept scanning helpers
# ------------------------------------------------------------------

def _find_term_positions(text: str, terms: list[str]) -> list[tuple[str, int]]:
    """Return (term, word_index) for every term found in text.

    Multi-word terms are matched as substrings first, then their position
    is mapped to the word index of their first token.
    """
    words = text.split()
    hits: list[tuple[str, int]] = []

    multi_word = sorted([t for t in terms if " " in t], key=len, reverse=True)
    single_word = set(t for t in terms if " " not in t)

    # Multi-word: search as substrings, record the word-level start position
    for term in multi_word:
        start = 0
        while True:
            idx = text.find(term, start)
            if idx == -1:
                break
            word_pos = text[:idx].count(" ")
            hits.append((term, word_pos))
            start = idx + len(term)

    # Single-word: scan the word list
    for i, w in enumerate(words):
        if w in single_word:
            hits.append((w, i))

    return hits


def _build_negation_mask(text: str, negation_cues: list[str],
                         window: int) -> set[int]:
    """Return the set of word indices that fall inside a negation window.

    If word i is a negation cue, then indices i+1 .. i+window are negated.
    """
    words = text.split()
    negated_positions: set[int] = set()
    for i, w in enumerate(words):
        if w in negation_cues:
            for j in range(i + 1, min(i + 1 + window, len(words))):
                negated_positions.add(j)
    return negated_positions


def _filter_negated(hits: list[tuple[str, int]],
                    negated: set[int]) -> list[tuple[str, int]]:
    """Remove hits whose word position falls inside a negation window."""
    return [(term, pos) for term, pos in hits if pos not in negated]


# ------------------------------------------------------------------
# Core classification
# ------------------------------------------------------------------

_MAX_SCORE = 30  # normalization ceiling for confidence


def classify_complaint(text: str, kb: dict) -> dict:
    """Classify a single complaint text using the knowledge base rules.

    Returns a dict with:
        matched_categories  - list of category ids that fired
        scores              - {category_id: float} confidence per category
        confidence_levels   - {category_id: "HIGH"/"MEDIUM"/"LOW"}
        matched_objects     - list of (term, concept_set) tuples found
        matched_issues      - list of (term, concept_set) tuples found
        matched_rules       - list of rule ids that fired
        final_category      - single best category (highest score) or "other"
        explanation         - human-readable reasoning string
    """
    clean = preprocess(text)

    concepts = kb["concepts"]
    negation_cues = set(concepts["negation_cues"])
    neg_window = concepts.get("negation_window", 3)

    # Build a negation mask once for the whole text
    negated_positions = _build_negation_mask(clean, negation_cues, neg_window)

    # --- Scan for object terms across all object concept sets ---
    object_hits: dict[str, list[str]] = {}  # set_name -> [matched terms]
    for set_name, terms in concepts["objects"].items():
        raw = _find_term_positions(clean, terms)
        kept = _filter_negated(raw, negated_positions)
        if kept:
            object_hits[set_name] = list({t for t, _ in kept})

    # --- Scan for issue terms across all issue concept sets ---
    issue_hits: dict[str, list[str]] = {}
    for set_name, terms in concepts["issues"].items():
        raw = _find_term_positions(clean, terms)
        kept = _filter_negated(raw, negated_positions)
        if kept:
            issue_hits[set_name] = list({t for t, _ in kept})

    # --- Count amplifier matches ---
    amp_raw = _find_term_positions(clean, concepts["amplifiers"])
    amplifier_count = len(amp_raw)

    # --- Evaluate every rule ---
    category_scores: dict[str, float] = {}
    fired_rules: list[str] = []
    rule_explanations: list[str] = []

    all_matched_objects: list[tuple[str, str]] = []
    all_matched_issues: list[tuple[str, str]] = []

    for rule in kb["rules"]:
        # Gather object hits that match any of the rule's object sets
        rule_obj_terms: list[str] = []
        rule_obj_sets: list[str] = []
        for oset in rule["objects"]:
            if oset in object_hits:
                rule_obj_terms.extend(object_hits[oset])
                rule_obj_sets.append(oset)

        # Gather issue hits that match any of the rule's issue sets
        rule_iss_terms: list[str] = []
        rule_iss_sets: list[str] = []
        for iset in rule["issues"]:
            if iset in issue_hits:
                rule_iss_terms.extend(issue_hits[iset])
                rule_iss_sets.append(iset)

        # A rule fires only when BOTH an object and an issue are present
        if not rule_obj_terms or not rule_iss_terms:
            continue

        fired_rules.append(rule["id"])

        obj_unique = set(rule_obj_terms)
        iss_unique = set(rule_iss_terms)

        raw_score = (len(obj_unique) + len(iss_unique)) * rule["priority"]
        raw_score += amplifier_count * 2
        confidence = min(raw_score / _MAX_SCORE, 1.0)

        cat = rule["category"]
        if cat not in category_scores or confidence > category_scores[cat]:
            category_scores[cat] = round(confidence, 3)

        for t in obj_unique:
            for s in rule_obj_sets:
                all_matched_objects.append((t, s))
        for t in iss_unique:
            for s in rule_iss_sets:
                all_matched_issues.append((t, s))

        rule_explanations.append(
            f"{rule['id']}: {rule['description']}  "
            f"[objects={list(obj_unique)}, issues={list(iss_unique)}, "
            f"conf={confidence:.2f}]"
        )

    # --- Optional regex fallback patterns ---
    # These patterns improve recall on short aspect-style reviews such as
    # "too expensive", "lift not working", or "long queue at check-in".
    for pattern_rule in kb.get("fallback_patterns", []):
        patterns = pattern_rule.get("patterns", [])
        if not any(re.search(pattern, clean) for pattern in patterns):
            continue

        cat = pattern_rule["category"]
        confidence = pattern_rule.get("confidence", 0.45)
        if cat not in category_scores or confidence > category_scores[cat]:
            category_scores[cat] = round(confidence, 3)

        rule_id = pattern_rule["id"]
        if rule_id not in fired_rules:
            fired_rules.append(rule_id)
        rule_explanations.append(
            f"{rule_id}: {pattern_rule['description']}  "
            f"[regex fallback, conf={confidence:.2f}]"
        )

    # --- Deduplicate matched concepts ---
    all_matched_objects = list(set(all_matched_objects))
    all_matched_issues = list(set(all_matched_issues))

    # --- Confidence levels ---
    def _level(score: float) -> str:
        if score >= 0.6:
            return "HIGH"
        if score >= 0.3:
            return "MEDIUM"
        return "LOW"

    confidence_levels = {c: _level(s) for c, s in category_scores.items()}

    # --- Final (best) category ---
    if category_scores:
        final_category = max(category_scores, key=category_scores.get)
    else:
        final_category = "other"

    # --- Human-readable explanation ---
    if rule_explanations:
        explanation = " | ".join(rule_explanations)
    else:
        explanation = "No rules matched. Classified as 'other'."

    return {
        "matched_categories": sorted(category_scores.keys()),
        "scores": category_scores,
        "confidence_levels": confidence_levels,
        "matched_objects": all_matched_objects,
        "matched_issues": all_matched_issues,
        "matched_rules": fired_rules,
        "final_category": final_category,
        "explanation": explanation,
    }
