"""Academic Streamlit demo for hotel complaint classification."""

from collections import Counter
from pathlib import Path
import ast

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from classifier import classify_complaint, load_knowledge_base
from test_suite_500 import TEST_SUITE

st.set_page_config(
    page_title="Hotel Complaint Classification System",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent

CATEGORY_META = {
    "housekeeping": ("Housekeeping", "🧹"),
    "maintenance": ("Maintenance", "🔧"),
    "staff": ("Staff Behavior", "👤"),
    "noise": ("Noise", "🔊"),
    "comfort": ("Room Comfort", "🛏"),
    "billing": ("Billing", "💳"),
    "food": ("Food and Beverage", "🍳"),
    "wifi": ("Wi-Fi", "📶"),
    "reservation": ("Reservation", "📋"),
    "other": ("Other", "❓"),
}

CATEGORY_COLORS = {
    "housekeeping": "#dc3545",
    "maintenance": "#fd7e14",
    "staff": "#ffc107",
    "noise": "#20c997",
    "comfort": "#0dcaf0",
    "billing": "#6f42c1",
    "food": "#d63384",
    "wifi": "#198754",
    "reservation": "#0d6efd",
    "other": "#adb5bd",
}


@st.cache_data
def load_data():
    kb = load_knowledge_base(str(ROOT / "improved_knowledge_base.json"))
    df = pd.read_csv(ROOT / "classified_complaints_v2.csv")
    return kb, df


kb, v2_df = load_data()


def category_name(cat_id):
    return CATEGORY_META.get(cat_id, ("Other", "❓"))[0]


def category_icon(cat_id):
    return CATEGORY_META.get(cat_id, ("Other", "❓"))[1]


def parse_scores(raw_scores):
    try:
        parsed = ast.literal_eval(str(raw_scores))
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def dataset_stats(df):
    total = len(df)
    other_count = int((df["final_category"] == "other").sum())
    return {
        "total": total,
        "matched": total - other_count,
        "other": other_count,
        "single": int((df["num_categories"] == 1).sum()),
        "multi": int((df["num_categories"] > 1).sum()),
    }


def category_frequency(df):
    counter = Counter()
    for categories in df["predicted_categories"]:
        for cat in str(categories).split(", "):
            if cat and cat != "other":
                counter[cat] += 1
    return counter


def parse_rule_list(raw_rules):
    text = str(raw_rules).strip()
    if not text or text.lower() == "nan":
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_label_set(raw_labels):
    labels = {
        part.strip()
        for part in str(raw_labels).split(",")
        if part.strip()
    }
    return labels or {"other"}


def benchmark_metrics(df, prediction_col):
    categories = list(CATEGORY_META.keys())
    tp = Counter()
    fp = Counter()
    fn = Counter()
    tn = Counter()
    exact = 0

    for _, row in df.iterrows():
        expected = parse_label_set(row["expected_labels"])
        predicted = parse_label_set(row[prediction_col])
        if expected == predicted:
            exact += 1
        for category in categories:
            in_expected = category in expected
            in_predicted = category in predicted
            if in_expected and in_predicted:
                tp[category] += 1
            elif not in_expected and in_predicted:
                fp[category] += 1
            elif in_expected and not in_predicted:
                fn[category] += 1
            else:
                tn[category] += 1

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
    return {
        "Exact Match": exact / len(df) if len(df) else 0.0,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Label Accuracy": label_accuracy,
    }


with st.sidebar:
    st.title("Hotel Complaint Classifier")
    st.caption("Rule-Based Decision Support Demo")
    st.divider()
    page = st.radio(
        "Navigation",
        [
            "Project Overview",
            "Live Classifier",
            "System Analytics",
            "Benchmark Comparison",
            "Knowledge Base",
            "Dataset Explorer",
        ],
        index=0,
    )
    st.divider()
    st.markdown("**System Snapshot**")
    c1, c2 = st.columns(2)
    c1.metric("Rules", len(kb["rules"]))
    c2.metric("Categories", len(kb["categories"]))
    obj_count = sum(len(v) for v in kb["concepts"]["objects"].values())
    issue_count = sum(len(v) for v in kb["concepts"]["issues"].values())
    c1, c2 = st.columns(2)
    c1.metric("Object Terms", obj_count)
    c2.metric("Issue Terms", issue_count)


if page == "Project Overview":
    st.title("Context-Aware Rule-Based Hotel Complaint Classification")
    st.markdown(
        "This application demonstrates an explainable complaint classification pipeline for hotel guest reviews. "
        "It is designed for academic presentation and reproducible analysis."
    )
    st.divider()

    st.subheader("Research Scope")
    st.markdown(
        "- **Dataset:** [Datafiniti Hotel Reviews](https://www.kaggle.com/datasets/datafiniti/hotel-reviews/data?select=7282_1.csv)\n"
        "- **Method:** Knowledge-base driven IF-THEN rules (no external API calls)\n"
        "- **Output:** Single-label and multi-label complaint categories with evidence and confidence"
    )

    st.subheader("Pipeline")
    st.code(
        "Input text\n"
        "  -> normalization\n"
        "  -> concept scanning (objects + issues)\n"
        "  -> negation filtering\n"
        "  -> rule matching\n"
        "  -> confidence scoring\n"
        "  -> category prediction + explanation",
        language=None,
    )

    st.subheader("Category Set")
    columns = st.columns(3)
    for idx, (cat_id, (name, icon)) in enumerate(CATEGORY_META.items()):
        if cat_id == "other":
            continue
        description = kb["categories"].get(cat_id, {}).get("description", "")
        columns[idx % 3].markdown(
            f"**{icon} {name}**  \n{description}"
        )

    st.divider()
    st.info(
        "The left menu provides direct access to interactive classification, analytics, rule inspection, and dataset exploration."
    )


elif page == "Live Classifier":
    st.header("Live Complaint Classifier")
    st.caption("Enter an English hotel complaint to inspect the full rule-based decision trace.")

    examples = {
        "Custom input": "",
        "Housekeeping issue": "The bathroom was filthy and there was mold in the shower. Hair was all over the towels.",
        "Staff issue": "The front desk staff was rude and unwilling to help resolve our issue.",
        "Maintenance issue": "The air conditioner and TV remote were both broken throughout our stay.",
        "Noise issue": "There was loud hallway noise and music all night, so we could not sleep.",
        "Billing issue": "We were charged twice and a hidden fee appeared at checkout.",
        "Multi-label complaint": "The room was dirty, staff was rude, and wifi kept disconnecting.",
        "Negation test": "The room was not dirty and the staff was not rude.",
    }

    selected = st.selectbox("Sample input", list(examples.keys()))
    user_text = st.text_area(
        "Complaint text (English)",
        value=examples[selected],
        height=130,
        placeholder="Example: The room was dirty and the staff was very rude.",
    )
    text_stats_col1, text_stats_col2 = st.columns(2)
    text_stats_col1.caption(f"Character count: {len(user_text)}")
    text_stats_col2.caption(f"Word count: {len(user_text.split()) if user_text.strip() else 0}")

    classify_button = st.button("Classify", type="primary", use_container_width=True)

    if classify_button and user_text.strip():
        result = classify_complaint(user_text, kb)
        st.divider()

        if result["matched_categories"]:
            detected = " | ".join(
                f"{category_icon(cat)} {category_name(cat)}"
                for cat in result["matched_categories"]
            )
            st.success(f"Detected categories: {detected}")
        else:
            st.warning("No known complaint category matched. Classified as Other.")

        best_score = max(result["scores"].values()) if result["scores"] else 0.0
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Primary Category", category_name(result["final_category"]))
        m2.metric("Matched Categories", len(result["matched_categories"]))
        m3.metric("Matched Rules", len(result["matched_rules"]))
        m4.metric("Highest Confidence", f"{best_score:.0%}")

        tab_scores, tab_evidence, tab_rules, tab_raw = st.tabs(
            ["Confidence Scores", "Evidence", "Activated Rules", "Raw JSON"]
        )

        with tab_scores:
            if result["scores"]:
                score_data = sorted(result["scores"].items(), key=lambda item: item[1], reverse=True)
                fig = go.Figure(
                    go.Bar(
                        x=[score for _, score in score_data],
                        y=[category_name(cat) for cat, _ in score_data],
                        orientation="h",
                        marker_color=[CATEGORY_COLORS.get(cat, "#6c757d") for cat, _ in score_data],
                        text=[result["confidence_levels"][cat] for cat, _ in score_data],
                        textposition="auto",
                    )
                )
                fig.update_layout(
                    xaxis_title="Confidence Score",
                    xaxis_range=[0, 1.1],
                    height=max(220, len(score_data) * 55 + 80),
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No confidence scores to display.")

        with tab_evidence:
            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("**Matched Objects**")
                if result["matched_objects"]:
                    for term, concept_set in sorted(set(result["matched_objects"])):
                        st.markdown(f"- `{term}` in *{concept_set}*")
                else:
                    st.caption("No object terms matched.")
            with col_right:
                st.markdown("**Matched Issues**")
                if result["matched_issues"]:
                    for term, concept_set in sorted(set(result["matched_issues"])):
                        st.markdown(f"- `{term}` in *{concept_set}*")
                else:
                    st.caption("No issue terms matched.")

        with tab_rules:
            if result["matched_rules"]:
                for rule in kb["rules"]:
                    if rule["id"] in result["matched_rules"]:
                        st.markdown(
                            f"**{rule['id']}** - {rule['description']}  \n"
                            f"Objects: `{', '.join(rule['objects'])}` | "
                            f"Issues: `{', '.join(rule['issues'])}` | "
                            f"Priority: {rule['priority']}"
                        )
            else:
                st.caption("No rules were activated.")

        with tab_raw:
            st.json(result)
            st.download_button(
                "Download result JSON",
                data=pd.Series(result).to_json(indent=2),
                file_name="classification_result.json",
                mime="application/json",
                use_container_width=True,
            )

    elif classify_button:
        st.warning("Please enter complaint text before classification.")
    else:
        st.info("Select a sample or enter your own text, then click Classify.")


elif page == "System Analytics":
    st.header("System Analytics")
    stats = dataset_stats(v2_df)
    frequency = category_frequency(v2_df)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Complaints", f"{stats['total']:,}")
    k2.metric("Classified", f"{stats['matched']:,}")
    k3.metric("Coverage", f"{(stats['matched'] / stats['total']) * 100:.1f}%")
    k4.metric("Single-label", f"{stats['single']:,}")
    k5.metric("Multi-label", f"{stats['multi']:,}")

    st.divider()
    st.subheader("Coverage Performance")
    c1, c2 = st.columns(2)

    with c1:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=(stats["matched"] / stats["total"]) * 100,
            number={"suffix": "%", "font": {"size": 42}},
            title={"text": "Coverage Rate"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": "#0d6efd"},
                "steps": [
                    {"range": [0, 50], "color": "#f8d7da"},
                    {"range": [50, 75], "color": "#fff3cd"},
                    {"range": [75, 100], "color": "#d1e7dd"},
                ],
            },
        ))
        fig_gauge.update_layout(height=300, margin=dict(t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with c2:
        pie_df = pd.DataFrame({
            "Type": ["Single-label", "Multi-label", "Unclassified"],
            "Count": [stats["single"], stats["multi"], stats["other"]],
        })
        fig_pie = px.pie(
            pie_df,
            values="Count",
            names="Type",
            color="Type",
            color_discrete_map={
                "Single-label": "#0d6efd",
                "Multi-label": "#198754",
                "Unclassified": "#adb5bd",
            },
            title="Prediction Type Distribution",
            hole=0.45,
        )
        fig_pie.update_traces(textinfo="percent+value")
        fig_pie.update_layout(height=300, margin=dict(t=40, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()
    st.subheader("Department-Level Complaint Analysis")

    final_counts = v2_df["final_category"].value_counts()
    category_order = [cat for cat in final_counts.index if cat != "other"]

    d1, d2 = st.columns(2)

    with d1:
        fig_count = go.Figure(go.Bar(
            x=[final_counts.get(cat, 0) for cat in category_order],
            y=[f"{category_icon(cat)} {category_name(cat)}" for cat in category_order],
            orientation="h",
            marker_color=[CATEGORY_COLORS.get(cat, "#6c757d") for cat in category_order],
            text=[final_counts.get(cat, 0) for cat in category_order],
            textposition="outside",
        ))
        fig_count.update_layout(
            title="Complaint Count by Category",
            height=400,
            yaxis=dict(autorange="reversed"),
            xaxis_title="Complaint Count",
            margin=dict(t=40, b=10, l=10, r=40),
        )
        st.plotly_chart(fig_count, use_container_width=True)

    with d2:
        total_classified = max(1, sum(final_counts.get(cat, 0) for cat in category_order))
        percentages = [final_counts.get(cat, 0) / total_classified * 100 for cat in category_order]
        fig_percent = go.Figure(go.Bar(
            x=percentages,
            y=[f"{category_icon(cat)} {category_name(cat)}" for cat in category_order],
            orientation="h",
            marker_color=[CATEGORY_COLORS.get(cat, "#6c757d") for cat in category_order],
            text=[f"{value:.1f}%" for value in percentages],
            textposition="outside",
        ))
        fig_percent.update_layout(
            title="Category Percentage Distribution",
            height=400,
            yaxis=dict(autorange="reversed"),
            xaxis_title="Percentage (%)",
            xaxis_range=[0, max(percentages) * 1.2 if percentages else 1],
            margin=dict(t=40, b=10, l=10, r=40),
        )
        st.plotly_chart(fig_percent, use_container_width=True)

    st.divider()
    st.subheader("Complaint Category Treemap")

    treemap_df = pd.DataFrame({
        "Category": [category_name(cat) for cat in category_order],
        "Count": [final_counts.get(cat, 0) for cat in category_order],
    })
    fig_tree = px.treemap(
        treemap_df,
        path=["Category"],
        values="Count",
        color="Count",
        color_continuous_scale=["#d4edda", "#28a745", "#155724"],
    )
    fig_tree.update_traces(textinfo="label+value+percent root", textfont_size=14)
    fig_tree.update_layout(height=400, margin=dict(t=10, b=10, l=10, r=10), coloraxis_showscale=False)
    st.plotly_chart(fig_tree, use_container_width=True)

    st.divider()
    st.subheader("Department Profile")

    r1, r2 = st.columns(2)
    all_cats = sorted(frequency.keys())

    with r1:
        radar_values = [frequency.get(cat, 0) for cat in all_cats]
        radar_labels = [category_name(cat) for cat in all_cats]
        fig_radar = go.Figure()
        if radar_values:
            fig_radar.add_trace(go.Scatterpolar(
                r=radar_values + [radar_values[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                fillcolor="rgba(13,110,253,0.15)",
                line_color="#0d6efd",
                name="Complaint Pattern",
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            title="Category Radar Chart",
            height=420,
            margin=dict(t=60, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with r2:
        confidence_rows = []
        for _, row in v2_df.iterrows():
            category = row["final_category"]
            if category == "other":
                continue
            score_dict = parse_scores(row.get("scores", "{}"))
            if score_dict:
                confidence_rows.append({"Category": category_name(category), "Confidence": max(score_dict.values())})

        if confidence_rows:
            confidence_df = pd.DataFrame(confidence_rows)
            fig_box = px.box(
                confidence_df,
                x="Category",
                y="Confidence",
                color="Category",
                title="Confidence Score Distribution by Category",
            )
            fig_box.update_layout(
                height=420,
                showlegend=False,
                xaxis_tickangle=-35,
                margin=dict(t=60, b=20),
                yaxis_title="Confidence Score",
            )
            st.plotly_chart(fig_box, use_container_width=True)

    st.divider()
    st.subheader("Classification Funnel")

    fig_funnel = go.Figure(go.Funnel(
        y=["Total Complaints", "Classified", "Single-label", "Multi-label", "Unclassified"],
        x=[stats["total"], stats["matched"], stats["single"], stats["multi"], stats["other"]],
        textinfo="value+percent initial",
        marker_color=["#0d6efd", "#198754", "#20c997", "#fd7e14", "#adb5bd"],
        connector_line_color="#dee2e6",
    ))
    fig_funnel.update_layout(height=350, margin=dict(t=10, b=10))
    st.plotly_chart(fig_funnel, use_container_width=True)

    st.divider()
    st.subheader("Multi-label Co-occurrence Analysis")
    st.markdown("When one complaint receives multiple labels, which categories appear together?")

    multi_df = v2_df[v2_df["num_categories"] > 1]
    pair_counter = Counter()
    for cats_str in multi_df["predicted_categories"]:
        parts = sorted([part.strip() for part in str(cats_str).split(",") if part.strip()])
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                pair_counter[(parts[i], parts[j])] += 1

    if pair_counter:
        top_pairs = pair_counter.most_common(12)
        pair_labels = [f"{category_name(a)} + {category_name(b)}" for (a, b), _ in top_pairs]
        pair_counts = [count for _, count in top_pairs]

        fig_pairs = go.Figure(go.Bar(
            x=pair_counts,
            y=pair_labels,
            orientation="h",
            marker_color="#6f42c1",
            text=pair_counts,
            textposition="auto",
        ))
        fig_pairs.update_layout(
            title="Most Frequent Category Pairs",
            height=max(300, len(top_pairs) * 35 + 80),
            yaxis=dict(autorange="reversed"),
            xaxis_title="Co-occurrence Count",
            margin=dict(t=40, b=10, l=10),
        )
        st.plotly_chart(fig_pairs, use_container_width=True)

    st.divider()
    st.subheader("Summary Table")
    rows = []
    for cat in category_order:
        cat_df = v2_df[v2_df["final_category"] == cat]
        rows.append(
            {
                "Category": f"{category_icon(cat)} {category_name(cat)}",
                "Final Count": len(cat_df),
                "Dataset Share (%)": f"{len(cat_df) / len(v2_df) * 100:.1f}",
                "Avg Labels per Entry": f"{cat_df['num_categories'].mean():.2f}",
                "Total Matches": frequency.get(cat, 0),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Evaluation Metrics (Test Suite)")

    all_categories = sorted(kb["categories"].keys())
    test_results = []
    for text_item, expected in TEST_SUITE:
        prediction = classify_complaint(text_item, kb)["matched_categories"]
        test_results.append((text_item, expected, prediction))

    tp_counter = Counter()
    fp_counter = Counter()
    fn_counter = Counter()

    for _, expected, predicted in test_results:
        expected_set = set(expected)
        predicted_set = set(predicted)
        for category in all_categories:
            if category in expected_set and category in predicted_set:
                tp_counter[category] += 1
            elif category not in expected_set and category in predicted_set:
                fp_counter[category] += 1
            elif category in expected_set and category not in predicted_set:
                fn_counter[category] += 1

    total_tp = sum(tp_counter.values())
    total_fp = sum(fp_counter.values())
    total_fn = sum(fn_counter.values())

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0
    )
    exact_match = sum(1 for _, exp, pred in test_results if set(exp) == set(pred))
    exact_match_pct = exact_match / len(test_results) * 100 if test_results else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{micro_precision * 100:.1f}%")
    m2.metric("Recall", f"{micro_recall * 100:.1f}%")
    m3.metric("F1", f"{micro_f1 * 100:.1f}%")
    m4.metric("Exact Match", f"{exact_match_pct:.0f}% ({exact_match}/{len(test_results)})")

    st.divider()
    metric_rows = []
    for category in all_categories:
        tp = tp_counter[category]
        fp = fp_counter[category]
        fn = fn_counter[category]
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision is not None and recall is not None and (precision + recall) > 0)
            else None
        )
        metric_rows.append(
            {
                "Category": f"{category_icon(category)} {category_name(category)}",
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Precision": f"{precision * 100:.0f}%" if precision is not None else "-",
                "Recall": f"{recall * 100:.0f}%" if recall is not None else "-",
                "F1": f"{f1 * 100:.0f}%" if f1 is not None else "-",
            }
        )
    st.markdown("**Per-Category Metrics**")
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Rule Activation Diagnostics**")
    rule_counter = Counter()
    for raw_rules in v2_df.get("matched_rules", pd.Series(dtype=str)):
        for rule_id in parse_rule_list(raw_rules):
            rule_counter[rule_id] += 1

    if rule_counter:
        rule_rows = []
        for rule in kb["rules"]:
            rid = rule["id"]
            count = rule_counter.get(rid, 0)
            rule_rows.append(
                {
                    "Rule ID": rid,
                    "Category": category_name(rule["category"]),
                    "Priority": rule["priority"],
                    "Activation Count": count,
                    "Rule Description": rule["description"],
                }
            )
        rule_df = pd.DataFrame(rule_rows).sort_values(["Activation Count", "Priority"], ascending=[False, False])
        st.dataframe(rule_df, use_container_width=True, hide_index=True)

        top_rules = rule_df.head(10)
        fig_rules = go.Figure(
            go.Bar(
                x=top_rules["Activation Count"].tolist(),
                y=top_rules["Rule ID"].tolist(),
                orientation="h",
                marker_color="#0d6efd",
                text=top_rules["Activation Count"].tolist(),
                textposition="auto",
            )
        )
        fig_rules.update_layout(
            title="Top Activated Rules",
            yaxis=dict(autorange="reversed"),
            xaxis_title="Activation Count",
            height=360,
            margin=dict(t=40, b=10, l=10, r=10),
        )
        st.plotly_chart(fig_rules, use_container_width=True)

    detailed_rows = []
    for idx, (text_item, expected, predicted) in enumerate(test_results, start=1):
        expected_set = set(expected)
        predicted_set = set(predicted)
        if expected_set == predicted_set:
            status = "Exact"
        elif expected_set & predicted_set:
            status = "Partial"
        else:
            status = "Mismatch"

        detailed_rows.append(
            {
                "Test ID": f"T{idx:02d}",
                "Status": status,
                "Expected": ", ".join(category_name(cat) for cat in expected) or "(none)",
                "Predicted": ", ".join(category_name(cat) for cat in predicted) or "(none)",
                "Text Preview": text_item[:95] + ("..." if len(text_item) > 95 else ""),
            }
        )

    st.markdown("**Full Test Suite Results**")
    st.dataframe(pd.DataFrame(detailed_rows), use_container_width=True, hide_index=True)

elif page == "Benchmark Comparison":
    st.header("Benchmark Comparison")
    st.caption(
        "Comparison of the explainable rule-based baseline, OpenRouter LLM classifier, "
        "and tuned hybrid pipeline on a 100-sample HRAST negative-review benchmark."
    )

    benchmark_path = ROOT / "openrouter_benchmark_results.csv"
    if not benchmark_path.exists():
        st.warning(
            "Benchmark results were not found. Run "
            "`python benchmark_openrouter.py --sample-size 100 --model openai/gpt-4o-mini` first."
        )
    else:
        benchmark_df = pd.read_csv(benchmark_path)

        st.subheader("Model Performance")
        metric_rows = []
        for model_name, column in [
            ("Rule-based", "rule_labels"),
            ("LLM", "llm_labels"),
            ("Hybrid (threshold >= 0.8)", "hybrid_labels"),
        ]:
            metrics = benchmark_metrics(benchmark_df, column)
            metric_rows.append(
                {
                    "Model": model_name,
                    "Exact Match": f"{metrics['Exact Match'] * 100:.2f}%",
                    "Precision": f"{metrics['Precision'] * 100:.2f}%",
                    "Recall": f"{metrics['Recall'] * 100:.2f}%",
                    "F1": f"{metrics['F1'] * 100:.2f}%",
                    "Label Accuracy": f"{metrics['Label Accuracy'] * 100:.2f}%",
                }
            )

        metrics_df = pd.DataFrame(metric_rows)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame(
            [
                {"Model": row["Model"], "Metric": metric, "Value": float(row[metric].strip("%"))}
                for row in metric_rows
                for metric in ["Precision", "Recall", "F1", "Exact Match"]
            ]
        )
        fig_benchmark = px.bar(
            chart_df,
            x="Model",
            y="Value",
            color="Metric",
            barmode="group",
            title="Rule-Based vs LLM vs Hybrid",
        )
        fig_benchmark.update_layout(yaxis_title="Score (%)", yaxis_range=[0, 100], height=420)
        st.plotly_chart(fig_benchmark, use_container_width=True)

        st.divider()
        st.subheader("Hybrid Decision Logic")
        st.code(
            "review\n"
            "  -> rule-based classifier\n"
            "      -> if rule confidence >= 0.8: accept rule prediction\n"
            "      -> otherwise: use OpenRouter LLM prediction\n"
            "  -> final hybrid label(s)",
            language=None,
        )
        c1, c2, c3 = st.columns(3)
        rule_accepted = (
            (benchmark_df["rule_labels"] != "other")
            & (benchmark_df["rule_confidence"] >= 0.8)
        ).sum()
        c1.metric("Benchmark Size", len(benchmark_df))
        c2.metric("Rule Accepted", int(rule_accepted))
        c3.metric("LLM Fallback Used", int(len(benchmark_df) - rule_accepted))

        st.divider()
        st.subheader("HRAST Aspect Mapping")
        mapping_rows = [
            ("Clean", "housekeeping"),
            ("Bathroom/Shower (toilet)", "housekeeping"),
            ("Facilities/Amenities", "maintenance"),
            ("Lift", "maintenance"),
            ("Staff", "staff"),
            ("Reception-checkin", "reservation"),
            ("Noise", "noise"),
            ("Restaurant (dinner), Breakfast, Bar", "food"),
            ("Wi-Fi", "wifi"),
            ("Value for money, Parking", "billing"),
            ("Comfort, Room, Bed", "comfort"),
        ]
        st.dataframe(
            pd.DataFrame(
                [
                    {"HRAST Aspect": source, "Project Category": category_name(target)}
                    for source, target in mapping_rows
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.subheader("Error Analysis")
        error_mode = st.selectbox(
            "Show cases where this model differs from the expected HRAST label",
            ["Rule-based", "LLM", "Hybrid"],
        )
        pred_col = {
            "Rule-based": "rule_labels",
            "LLM": "llm_labels",
            "Hybrid": "hybrid_labels",
        }[error_mode]
        errors = benchmark_df[
            benchmark_df.apply(
                lambda row: parse_label_set(row["expected_labels"]) != parse_label_set(row[pred_col]),
                axis=1,
            )
        ].copy()
        st.caption(f"{len(errors)} mismatches out of {len(benchmark_df)} benchmark examples.")
        display_cols = [
            "review",
            "expected_labels",
            "rule_labels",
            "rule_confidence",
            "llm_labels",
            "hybrid_labels",
            "llm_rationale",
        ]
        st.dataframe(errors[display_cols].head(30), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Academic Interpretation")
        st.markdown(
            "- The rule-based model is transparent and deterministic, but has lower semantic coverage.\n"
            "- The LLM improves recall and F1 by handling flexible language better.\n"
            "- The tuned hybrid model keeps high-confidence rule decisions and delegates uncertain cases to the LLM.\n"
            "- This supports the final architecture: explainable rules as a first layer, LLM fallback as a semantic recovery layer."
        )

elif page == "Knowledge Base":
    st.header("Knowledge Base Explorer")
    st.caption("Inspect categories, concept sets, and the exact rule definitions used by the classifier.")

    tab_categories, tab_objects, tab_issues, tab_language = st.tabs(
        ["Categories and Rules", "Object Concepts", "Issue Concepts", "Language Controls"]
    )

    with tab_categories:
        for category_id, category in kb["categories"].items():
            with st.expander(f"{category_icon(category_id)} {category_name(category_id)}"):
                st.write(category["description"])
                related_rules = [rule for rule in kb["rules"] if rule["category"] == category_id]
                if related_rules:
                    for rule in related_rules:
                        st.markdown(
                            f"- **{rule['id']}** (priority {rule['priority']}): {rule['description']}"
                        )

    with tab_objects:
        for concept_name, terms in kb["concepts"]["objects"].items():
            with st.expander(f"{concept_name} ({len(terms)} terms)"):
                st.write(", ".join(sorted(terms)))

    with tab_issues:
        for concept_name, terms in kb["concepts"]["issues"].items():
            with st.expander(f"{concept_name} ({len(terms)} terms)"):
                st.write(", ".join(sorted(terms)))

    with tab_language:
        st.markdown("**Amplifiers** increase confidence when severe language appears in text.")
        st.write(", ".join(sorted(kb["concepts"]["amplifiers"])))
        st.divider()
        st.markdown("**Negation cues** suppress false positives near issue terms.")
        st.write(", ".join(sorted(kb["concepts"]["negation_cues"])))
        negation_window = kb["concepts"]["negation_window"]
        st.markdown(f"Negation window: `{negation_window}` token(s)")

        st.markdown("### Why a 3-Token Negation Window?")
        st.markdown(
            "In English hotel reviews, negation usually affects the adjective or issue phrase that "
            "appears immediately after the negation cue. The classifier therefore suppresses issue "
            f"terms that occur within the next **{negation_window} tokens** after cues such as "
            "`not`, `never`, `no`, `didnt`, or `wasnt`."
        )

        neg_col1, neg_col2 = st.columns(2)
        with neg_col1:
            st.success("**Suppressed complaint term**")
            st.code(
                "The room was not dirty\n"
                "tokens: the | room | was | not | dirty\n"
                "not -> dirty is within 1 token\n"
                "dirty is ignored",
                language=None,
            )
            st.code(
                "The staff was not very rude\n"
                "not -> very -> rude\n"
                "rude is within 2 tokens\n"
                "rude is ignored",
                language=None,
            )
        with neg_col2:
            st.warning("**Valid complaint remains active**")
            st.code(
                "I was not happy but the room was dirty\n"
                "not -> happy -> but -> the\n"
                "dirty appears outside the 3-token window\n"
                "dirty remains active",
                language=None,
            )
            st.code(
                "The hotel was not cheap and the shower was broken\n"
                "not modifies cheap, not broken\n"
                "broken remains active",
                language=None,
            )

        st.info(
            "This rule is intentionally conservative: it reduces false positives such as "
            "`not dirty` or `not rude`, while still allowing later complaints in the same sentence."
        )


elif page == "Dataset Explorer":
    st.header("Dataset Explorer")
    st.markdown(
        "Explore the classified complaint dataset. "
        "Source: [Datafiniti Hotel Reviews (Kaggle)](https://www.kaggle.com/datasets/datafiniti/hotel-reviews/data?select=7282_1.csv)"
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        category_filter = st.multiselect(
            "Filter by final category",
            options=sorted(v2_df["final_category"].unique()),
            format_func=category_name,
        )
    with f2:
        label_filter = st.selectbox(
            "Filter by label count",
            ["All", "Single-label (1)", "Multi-label (2+)", "Unclassified (0)"],
        )
    with f3:
        search_query = st.text_input("Keyword search in complaint text")

    filtered = v2_df.copy()
    if category_filter:
        filtered = filtered[filtered["final_category"].isin(category_filter)]
    if label_filter == "Single-label (1)":
        filtered = filtered[filtered["num_categories"] == 1]
    elif label_filter == "Multi-label (2+)":
        filtered = filtered[filtered["num_categories"] > 1]
    elif label_filter == "Unclassified (0)":
        filtered = filtered[filtered["num_categories"] == 0]
    if search_query.strip():
        filtered = filtered[
            filtered["original_text"].astype(str).str.contains(search_query.strip(), case=False, na=False)
        ]

    st.caption(f"Showing {len(filtered)} of {len(v2_df)} complaints")
    st.download_button(
        "Download filtered dataset (CSV)",
        data=filtered.to_csv(index=False),
        file_name="filtered_complaints.csv",
        mime="text/csv",
        use_container_width=True,
    )

    for _, row in filtered.head(50).iterrows():
        full_text = str(row["original_text"])
        preview = full_text[:110] + "..." if len(full_text) > 110 else full_text
        category_id = row["final_category"]

        with st.expander(preview, expanded=False):
            st.markdown(f"**Final category:** {category_icon(category_id)} {category_name(category_id)}")
            if int(row["num_categories"]) > 1:
                st.caption(f"All predicted categories: {row['predicted_categories']}")
            parsed_scores = parse_scores(row.get("scores", "{}"))
            if parsed_scores:
                st.caption(f"Scores: {parsed_scores}")
            st.markdown(full_text)
