"""
Streamlit interface for the Context-Aware Rule-Based
Hotel Complaint Classification System.

Run:  streamlit run app.py
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from classifier import load_knowledge_base, classify_complaint

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Hotel Complaint Classifier",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Cached data loading
# ------------------------------------------------------------------
ROOT = Path(__file__).parent

CATEGORY_COLORS = {
    "housekeeping": "#dc3545",
    "maintenance":  "#fd7e14",
    "staff":        "#ffc107",
    "noise":        "#20c997",
    "comfort":      "#0dcaf0",
    "billing":      "#6f42c1",
    "food":         "#d63384",
    "wifi":         "#198754",
    "reservation":  "#0d6efd",
    "other":        "#adb5bd",
}

CATEGORY_ICONS = {
    "housekeeping": "🧹",
    "maintenance":  "🔧",
    "staff":        "👤",
    "noise":        "🔊",
    "comfort":      "🛏️",
    "billing":      "💳",
    "food":         "🍳",
    "wifi":         "📶",
    "reservation":  "📋",
    "other":        "❓",
}


@st.cache_data
def load_data():
    kb = load_knowledge_base(str(ROOT / "improved_knowledge_base.json"))
    v1 = pd.read_csv(ROOT / "classified_complaints.csv")
    v2 = pd.read_csv(ROOT / "classified_complaints_v2.csv")
    return kb, v1, v2


kb, v1_df, v2_df = load_data()

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.title("🏨 Hotel Complaint Classifier")
    st.caption("Context-Aware Rule-Based System")
    st.divider()

    page = st.radio(
        "Navigate",
        ["Live Classifier", "Dashboard", "Knowledge Base", "Dataset Explorer"],
        index=0,
    )

    st.divider()
    st.markdown("**System Stats**")
    col1, col2 = st.columns(2)
    col1.metric("Rules", len(kb["rules"]))
    col2.metric("Categories", len(kb["categories"]))
    obj_count = sum(len(v) for v in kb["concepts"]["objects"].values())
    iss_count = sum(len(v) for v in kb["concepts"]["issues"].values())
    col1, col2 = st.columns(2)
    col1.metric("Object Terms", obj_count)
    col2.metric("Issue Terms", iss_count)

    st.divider()
    st.markdown(
        "**Term Project**  \n"
        "Knowledge Base Systems  \n"
        "Context-Aware Rule-Based  \n"
        "Hotel Complaint Classification"
    )


# ==================================================================
# PAGE: Live Classifier
# ==================================================================
if page == "Live Classifier":
    st.header("Live Complaint Classifier")
    st.markdown(
        "Type or paste a hotel complaint below, then press **Classify**."
    )

    EXAMPLES = {
        "(Write your own)": "",
        "Housekeeping — filthy bathroom, mold, hair": "The bathroom was filthy and there was mold in the shower. Hair on the towels. Disgusting!",
        "Staff — rude front desk": "The front desk staff was incredibly rude and refused to help us with our problem.",
        "Maintenance — broken AC and TV": "The air conditioning was broken and the TV remote did not work at all.",
        "Noise — loud music, no sleep": "Couldn't sleep all night because of loud music and partying in the hallway until 4 AM.",
        "Food — terrible breakfast": "The breakfast was terrible. Cold eggs, stale bread, and the coffee was awful.",
        "Wi-Fi — slow and dropping": "The wifi kept dropping every few minutes. Completely unusable for work.",
        "Billing — double charged": "They double-charged my credit card and added a hidden resort fee nobody mentioned.",
        "Reservation — canceled, overbooked": "Our reservation was canceled the day we arrived. The hotel was overbooked!",
        "Multi-label — dirty + rude + wifi": "The room was dirty and smelly, the staff was rude, and the wifi was unusable.",
        "Negation test — NOT dirty (positive)": "The room was not dirty at all. The staff was not rude. Everything was great.",
    }

    selected = st.selectbox("Or pick an example:", list(EXAMPLES.keys()))
    example_text = EXAMPLES[selected]

    user_text = st.text_area(
        "Enter a hotel complaint:",
        value=example_text,
        height=120,
        placeholder="e.g. The room was dirty and the staff was very rude...",
    )

    classify_btn = st.button("Classify", type="primary", use_container_width=True)

    if classify_btn and user_text.strip():
        result = classify_complaint(user_text, kb)

        # -- Result header --
        if result["matched_categories"]:
            cats_display = "  ".join(
                f"{CATEGORY_ICONS.get(c, '')} **{kb['categories'][c]['name']}**"
                for c in result["matched_categories"]
            )
            st.success(f"**Categories detected:** {cats_display}")
        else:
            st.warning("No complaint category matched. Classified as **Other**.")

        # -- Metrics row --
        m_cols = st.columns(4)
        m_cols[0].metric("Final Category",
                         kb["categories"].get(result["final_category"], {}).get("name", "Other"))
        m_cols[1].metric("Categories Found", len(result["matched_categories"]))
        m_cols[2].metric("Rules Fired", len(result["matched_rules"]))
        best_score = max(result["scores"].values()) if result["scores"] else 0
        m_cols[3].metric("Highest Confidence", f"{best_score:.0%}")

        # -- Detailed tabs --
        tab_scores, tab_evidence, tab_rules, tab_raw = st.tabs(
            ["Scores", "Evidence", "Rules Fired", "Raw JSON"]
        )

        with tab_scores:
            if result["scores"]:
                score_df = pd.DataFrame([
                    {
                        "Category": kb["categories"][c]["name"],
                        "Score": s,
                        "Confidence": result["confidence_levels"][c],
                    }
                    for c, s in sorted(result["scores"].items(),
                                       key=lambda x: x[1], reverse=True)
                ])
                fig = go.Figure(go.Bar(
                    x=score_df["Score"],
                    y=score_df["Category"],
                    orientation="h",
                    marker_color=[CATEGORY_COLORS.get(c, "#6c757d")
                                  for c in result["scores"].keys()],
                    text=score_df["Confidence"],
                    textposition="auto",
                ))
                fig.update_layout(
                    xaxis_title="Confidence Score",
                    yaxis_title="",
                    height=max(200, len(score_df) * 50 + 80),
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_range=[0, 1.1],
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No scores to display.")

        with tab_evidence:
            ev_col1, ev_col2 = st.columns(2)
            with ev_col1:
                st.markdown("**Matched Objects**")
                if result["matched_objects"]:
                    for term, concept_set in sorted(set(
                        (t, s) for t, s in result["matched_objects"]
                    )):
                        st.markdown(f"- `{term}` from *{concept_set}*")
                else:
                    st.caption("No object terms matched.")
            with ev_col2:
                st.markdown("**Matched Issues**")
                if result["matched_issues"]:
                    for term, concept_set in sorted(set(
                        (t, s) for t, s in result["matched_issues"]
                    )):
                        st.markdown(f"- `{term}` from *{concept_set}*")
                else:
                    st.caption("No issue terms matched.")

        with tab_rules:
            if result["matched_rules"]:
                for rule in kb["rules"]:
                    if rule["id"] in result["matched_rules"]:
                        st.markdown(
                            f"**{rule['id']}** — {rule['description']}  \n"
                            f"Objects: `{', '.join(rule['objects'])}`  |  "
                            f"Issues: `{', '.join(rule['issues'])}`  |  "
                            f"Priority: {rule['priority']}"
                        )
            else:
                st.caption("No rules fired.")

        with tab_raw:
            display_result = {
                k: v for k, v in result.items()
                if k not in ("matched_objects", "matched_issues")
            }
            display_result["matched_objects"] = [
                {"term": t, "set": s} for t, s in result["matched_objects"]
            ]
            display_result["matched_issues"] = [
                {"term": t, "set": s} for t, s in result["matched_issues"]
            ]
            st.json(display_result)

    elif classify_btn and not user_text.strip():
        st.warning("Please enter a complaint text first.")
    else:
        st.info("Select an example or write your own complaint, then press **Classify**.")


# ==================================================================
# PAGE: Dashboard
# ==================================================================
elif page == "Dashboard":
    st.header("Classification Dashboard")

    # -- v1 vs v2 overview --
    st.subheader("v1 vs v2 Comparison")

    def stats(df):
        t = len(df)
        o = (df["final_category"] == "other").sum()
        return {
            "total": t, "matched": t - o, "other": o,
            "single": (df["num_categories"] == 1).sum(),
            "multi": (df["num_categories"] > 1).sum(),
        }

    s1, s2 = stats(v1_df), stats(v2_df)

    mc = st.columns(5)
    mc[0].metric("Total", s2["total"])
    mc[1].metric("Matched", s2["matched"],
                 delta=f"+{s2['matched']-s1['matched']} vs v1")
    mc[2].metric("Unclassified", s2["other"],
                 delta=f"{s2['other']-s1['other']} vs v1", delta_color="inverse")
    mc[3].metric("Single-Label", s2["single"],
                 delta=f"{s2['single']-s1['single']:+d} vs v1")
    mc[4].metric("Multi-Label", s2["multi"],
                 delta=f"{s2['multi']-s1['multi']:+d} vs v1")

    # -- Charts row 1 --
    ch1, ch2 = st.columns(2)

    with ch1:
        fig_cov = go.Figure()
        fig_cov.add_trace(go.Bar(
            name="v1", x=["Matched", "Unclassified"],
            y=[s1["matched"], s1["other"]], marker_color="#6c757d",
        ))
        fig_cov.add_trace(go.Bar(
            name="v2", x=["Matched", "Unclassified"],
            y=[s2["matched"], s2["other"]], marker_color="#0d6efd",
        ))
        fig_cov.update_layout(
            barmode="group", title="Coverage: v1 vs v2",
            yaxis_title="Complaints", height=350,
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig_cov, use_container_width=True)

    with ch2:
        pie_data = pd.DataFrame({
            "Type": ["Single Category", "Multi-Category", "Unclassified"],
            "Count": [s2["single"], s2["multi"], s2["other"]],
        })
        fig_pie = px.pie(
            pie_data, values="Count", names="Type",
            color="Type",
            color_discrete_map={
                "Single Category": "#0d6efd",
                "Multi-Category": "#198754",
                "Unclassified": "#adb5bd",
            },
            title="v2 Classification Type Breakdown",
            hole=0.4,
        )
        fig_pie.update_layout(height=350, margin=dict(t=40, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    # -- Charts row 2 --
    st.subheader("Category Frequency (Multi-Label Counts)")

    def cat_freq(df):
        counter = Counter()
        for cats_str in df["predicted_categories"]:
            for c in str(cats_str).split(", "):
                if c and c != "other":
                    counter[c] += 1
        return counter

    v1_cats, v2_cats = cat_freq(v1_df), cat_freq(v2_df)
    all_cat_names = sorted(set(v1_cats) | set(v2_cats))

    fig_cats = go.Figure()
    fig_cats.add_trace(go.Bar(
        name="v1",
        y=[kb["categories"][c]["name"] for c in all_cat_names],
        x=[v1_cats.get(c, 0) for c in all_cat_names],
        orientation="h", marker_color="#6c757d",
    ))
    fig_cats.add_trace(go.Bar(
        name="v2",
        y=[kb["categories"][c]["name"] for c in all_cat_names],
        x=[v2_cats.get(c, 0) for c in all_cat_names],
        orientation="h", marker_color="#0d6efd",
    ))
    fig_cats.update_layout(
        barmode="group", height=400,
        xaxis_title="Frequency", yaxis_title="",
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_cats, use_container_width=True)

    # -- v2 final category distribution --
    st.subheader("v2 Final Category Distribution")
    final_counts = v2_df["final_category"].value_counts()
    fig_final = go.Figure(go.Bar(
        x=final_counts.values,
        y=[f"{CATEGORY_ICONS.get(c, '')} {c}" for c in final_counts.index],
        orientation="h",
        marker_color=[CATEGORY_COLORS.get(c, "#6c757d") for c in final_counts.index],
        text=final_counts.values,
        textposition="auto",
    ))
    fig_final.update_layout(
        height=400, yaxis=dict(autorange="reversed"),
        xaxis_title="Number of Complaints",
        margin=dict(t=10, b=10, l=10),
    )
    st.plotly_chart(fig_final, use_container_width=True)


# ==================================================================
# PAGE: Knowledge Base Explorer
# ==================================================================
elif page == "Knowledge Base":
    st.header("Knowledge Base Explorer")

    kb_tab1, kb_tab2, kb_tab3 = st.tabs(
        ["Categories & Rules", "Object Concepts", "Issue Concepts"]
    )

    with kb_tab1:
        st.subheader("Complaint Categories")
        for cid, cat in kb["categories"].items():
            with st.expander(f"{CATEGORY_ICONS.get(cid, '')}  {cat['name']}"):
                st.write(cat["description"])
                related_rules = [r for r in kb["rules"] if r["category"] == cid]
                if related_rules:
                    st.markdown("**Rules:**")
                    for r in related_rules:
                        st.markdown(
                            f"- **{r['id']}** (priority {r['priority']}): "
                            f"{r['description']}"
                        )

    with kb_tab2:
        st.subheader("Object Concept Sets")
        st.caption(
            "Objects represent physical things, places, or services that guests mention. "
            "An object alone does not indicate a complaint."
        )
        for name, terms in kb["concepts"]["objects"].items():
            with st.expander(f"{name} ({len(terms)} terms)"):
                st.write(", ".join(sorted(terms)))

    with kb_tab3:
        st.subheader("Issue Concept Sets")
        st.caption(
            "Issues represent problem descriptions and negative states. "
            "An issue must co-occur with an object for a rule to fire."
        )
        for name, terms in kb["concepts"]["issues"].items():
            with st.expander(f"{name} ({len(terms)} terms)"):
                st.write(", ".join(sorted(terms)))

        st.divider()
        st.subheader("Negative Amplifiers")
        st.write(", ".join(sorted(kb["concepts"]["amplifiers"])))
        st.subheader("Negation Cues")
        st.write(", ".join(sorted(kb["concepts"]["negation_cues"])))
        st.metric("Negation Window", f"{kb['concepts']['negation_window']} words")


# ==================================================================
# PAGE: Dataset Explorer
# ==================================================================
elif page == "Dataset Explorer":
    st.header("Dataset Explorer")

    st.markdown("Browse the classified complaint dataset (v2).")

    # Filters
    fc1, fc2 = st.columns(2)
    with fc1:
        cat_filter = st.multiselect(
            "Filter by final category",
            options=sorted(v2_df["final_category"].unique()),
            default=None,
        )
    with fc2:
        label_filter = st.selectbox(
            "Label count",
            ["All", "Single (1)", "Multi (2+)", "Unclassified (0)"],
        )

    filtered = v2_df.copy()
    if cat_filter:
        filtered = filtered[filtered["final_category"].isin(cat_filter)]
    if label_filter == "Single (1)":
        filtered = filtered[filtered["num_categories"] == 1]
    elif label_filter == "Multi (2+)":
        filtered = filtered[filtered["num_categories"] > 1]
    elif label_filter == "Unclassified (0)":
        filtered = filtered[filtered["num_categories"] == 0]

    st.caption(f"Showing {len(filtered)} of {len(v2_df)} complaints")

    for _, row in filtered.head(50).iterrows():
        text_preview = str(row["original_text"])[:250]
        if len(str(row["original_text"])) > 250:
            text_preview += "..."

        cat_label = row["final_category"]
        icon = CATEGORY_ICONS.get(cat_label, "")
        color = CATEGORY_COLORS.get(cat_label, "#6c757d")

        with st.container(border=True):
            rc1, rc2 = st.columns([4, 1])
            with rc1:
                st.markdown(text_preview)
            with rc2:
                st.markdown(
                    f"<span style='background:{color};color:white;"
                    f"padding:4px 10px;border-radius:12px;font-size:0.85em'>"
                    f"{icon} {cat_label}</span>",
                    unsafe_allow_html=True,
                )
                if row["num_categories"] > 1:
                    st.caption(f"All: {row['predicted_categories']}")
