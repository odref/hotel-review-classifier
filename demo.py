"""
Aqua Fantasy Aquapark Hotel & Spa — Ozel Demo
Aqua Fantasy Aquapark Hotel & Spa — Ozel Sikayet Siniflandirma Demo

Calistirma:  streamlit run demo.py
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
st.set_page_config(
    page_title="Otel Sikayet Siniflandirma Sistemi — Demo",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ------------------------------------------------------------------

ROOT = Path(__file__).parent

CATEGORY_TR = {
    "housekeeping": ("Temizlik / Kat Hizmetleri", "🧹"),
    "maintenance":  ("Bakim / Teknik Ariza",       "🔧"),
    "staff":        ("Personel Davranisi",          "👤"),
    "noise":        ("Gurultu",                     "🔊"),
    "comfort":      ("Oda Konforu",                 "🛏️"),
    "billing":      ("Fatura / Fiyatlandirma",      "💳"),
    "food":         ("Yiyecek & Icecek",            "🍳"),
    "wifi":         ("Wi-Fi / Internet",            "📶"),
    "reservation":  ("Rezervasyon / Giris Islemi",  "📋"),
    "other":        ("Diger / Siniflandirilamadi",   "❓"),
}

CATEGORY_COLORS = {
    "housekeeping": "#dc3545", "maintenance": "#fd7e14",
    "staff": "#ffc107", "noise": "#20c997", "comfort": "#0dcaf0",
    "billing": "#6f42c1", "food": "#d63384", "wifi": "#198754",
    "reservation": "#0d6efd", "other": "#adb5bd",
}


@st.cache_data
def load_data():
    kb = load_knowledge_base(str(ROOT / "improved_knowledge_base.json"))
    v2 = pd.read_csv(ROOT / "classified_complaints_v2.csv")
    return kb, v2


kb, v2_df = load_data()


def tr_name(cat_id):
    return CATEGORY_TR.get(cat_id, ("Diger", "❓"))[0]


def tr_icon(cat_id):
    return CATEGORY_TR.get(cat_id, ("Diger", "❓"))[1]


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.image(str(ROOT / "aqua_fantasy_logo.png"), width=160)
    st.title("Otel Sikayet Siniflandirma")
    st.caption("Kural Tabanli Akilli Sistem")
    st.divider()

    page = st.radio(
        "Sayfa Sec",
        [
            "Proje Tanitimi",
            "Canli Siniflandirici",
            "Sistem Paneli",
            "Bilgi Tabani",
            "Veri Seti Gezgini",
        ],
        index=0,
    )

    st.divider()
    st.markdown("**Sistem Ozellikleri**")
    c1, c2 = st.columns(2)
    c1.metric("Kural", len(kb["rules"]))
    c2.metric("Kategori", len(kb["categories"]))
    obj_n = sum(len(v) for v in kb["concepts"]["objects"].values())
    iss_n = sum(len(v) for v in kb["concepts"]["issues"].values())
    c1, c2 = st.columns(2)
    c1.metric("Nesne Terimi", obj_n)
    c2.metric("Sorun Terimi", iss_n)

    st.divider()
    st.markdown(
        "**Hazirlayan:** Doruk Rusvenli  \n"
        "**Demo:** Aqua Fantasy Aquapark  \n"
        "Hotel & Spa  \n"
        "**Hazirlayan:** Doruk Rusvenli"
    )


# ==================================================================
# SAYFA: Proje Tanitimi
# ==================================================================
if page == "Proje Tanitimi":
    st.title("🏨 Baglamsal Kural Tabanli Otel Sikayet Siniflandirma Sistemi")
    st.markdown(
        "**Bu demo, Aqua Fantasy Aquapark Hotel & Spa IT Muduru "
        "Sayin Onur Yapici'ya ozel olarak hazirlanmistir.**"
    )
    st.divider()

    st.subheader("Proje Nedir?")
    st.markdown("""
    Bu sistem, otel misafirlerinin **Ingilizce yorum ve sikayetlerini** otomatik
    olarak analiz ederek **9 farkli sikayet kategorisine** siniflandiran bir
    **kural tabanli yapay zeka** motorudur.

    Veri seti olarak Kaggle uzerindeki
    [Datafiniti Hotel Reviews](https://www.kaggle.com/datasets/datafiniti/hotel-reviews/data?select=7282_1.csv)
    veri seti kullanilmistir (10.000 otel yorumu).

    Makine ogrenimi veya API kullanmaz — tamamen **bilgi tabani ve
    IF-THEN kurallari** ile calisir. Bu sayede:

    - Her karar **izlenebilir ve aciklanabilir**
    - Yeni kurallar eklemek icin sadece JSON dosyasi guncellenir
    - GPU veya bulut servisi gerektirmez
    - Milisaniyeler icinde sonuc verir
    """)

    st.divider()
    st.subheader("Nasil Calisir?")

    st.markdown("""
    ```
    Misafir Yorumu (Ingilizce)
         |
         v
    On Isleme -----------> kucuk harfe cevir, noktalama temizle
         |
         v
    Kavram Tarama -------> "bathroom", "dirty", "rude" gibi terimleri bul
         |
         v
    Olumsuzluk Kontrolu -> "not dirty" gibi ifadeleri filtrele
         |
         v
    Kural Degerlendirme -> IF nesne + sorun THEN kategori
         |
         v
    Guven Puanlama ------> daha cok eslesen terim = daha yuksek guven
         |
         v
    Sonuc: Kategori(ler) + Puan + Aciklama
    ```
    """)

    st.divider()
    st.subheader("9 Sikayet Kategorisi")

    cat_cols = st.columns(3)
    for i, (cid, (name, icon)) in enumerate(CATEGORY_TR.items()):
        if cid == "other":
            continue
        col = cat_cols[i % 3]
        desc = kb["categories"].get(cid, {}).get("description", "")
        col.markdown(
            f"<div style='background:{CATEGORY_COLORS[cid]}15;"
            f"border-left:4px solid {CATEGORY_COLORS[cid]};"
            f"padding:12px;border-radius:8px;margin-bottom:10px'>"
            f"<b>{icon} {name}</b><br>"
            f"<span style='font-size:0.85em'>{desc}</span></div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Neden Kural Tabanli?")

    col_rule, col_ml = st.columns(2)
    with col_rule:
        st.markdown("""
        **Kural Tabanli Sistem (Bu Proje)**
        - ✅ Tam aciklanabilirlik
        - ✅ Egitim verisi gerekmez
        - ✅ GPU / API gerekmez
        - ✅ Alan uzmani kolayca guncelleyebilir
        - ✅ Aninda calisir
        - ⚠️ ~%75 kapsam
        - ⚠️ Yeni dil kaliplarina manuel uyum
        """)
    with col_ml:
        st.markdown("""
        **Makine Ogrenimi / LLM**
        - ⚠️ "Kara kutu" kararlar
        - ❌ Buyuk egitim verisi gerekir
        - ❌ GPU veya bulut API gerekir
        - ❌ Guncelleme icin yeniden egitim
        - ❌ API maliyeti
        - ✅ ~%90-95 kapsam
        - ✅ Yeni kaliplari otomatik ogrenir
        """)

    st.divider()
    st.subheader("Otel Sektorune Faydasi")
    st.markdown("""
    Aqua Fantasy gibi buyuk bir tesis icin bu sistem:

    1. **Booking.com / TripAdvisor yorumlarini** otomatik kategorize edebilir
    2. **Hangi departmanda sorun var** aninda gorunur (Temizlik mi? Personel mi? Teknik mi?)
    3. **Trend analizi** — aylik bazda hangi sikayet kategorisi artiyor?
    4. **Hizli mudahale** — yonetim dogru departmani aninda bilgilendirir
    5. **Misafir memnuniyeti** olcumu icin somut veri saglar

    > *Ornegin: Bir haftada 50 yorum geldi, 30'u "Temizlik" kategorisinde →
    > Kat hizmetleri mudurune otomatik uyari gonderilebilir.*
    """)

    st.divider()
    st.subheader("Proje Adimlari")
    steps = [
        ("1. Veri Kesfi", "10.000 otel yorumu incelendi, sutunlar ve dagililar analiz edildi"),
        ("2. On Isleme", "Metin temizligi, etiketleme, sikayet/sikayet-disi ayirimi"),
        ("3. Bilgi Tabani Tasarimi", "9 kategori, 180 nesne terimi, 368 sorun terimi, 16 kural"),
        ("4. Cikarim Motoru", "Kurallari uygulayan siniflandirici fonksiyon"),
        ("5. Hata Analizi", "v1 → v2 iyilestirme, kapsam %61.8 → %74.9"),
        ("6. Degerlendirme & Demo", "Test paketi, gorsellestirme, bu arayuz"),
    ]
    for title, desc in steps:
        st.markdown(f"**{title}** — {desc}")

    st.info("**Soldaki menuyu kullanarak diger sayfalari gezebilirsiniz.** "
            "\"Canli Siniflandirici\" sayfasinda sistemi kendiniz test edebilirsiniz.")


# ==================================================================
# SAYFA: Canli Siniflandirici
# ==================================================================
elif page == "Canli Siniflandirici":
    st.header("🔍 Canli Sikayet Siniflandirici")
    st.markdown(
        "Asagidaki kutuya bir otel sikayeti yazip **Siniflandir** butonuna "
        "basin. Sistem yorumu analiz edecektir.  \n"
        "*Not: Sistem Ingilizce yorumlar uzerinde calisir. "
        "Turkce metin girmek isterseniz once ceviriniz.*"
    )

    EXAMPLES = {
        "(Kendi cumlenizi yazin)": "",
        "Temizlik — kirli banyo, kuf": "The bathroom was filthy and there was mold in the shower. Hair on the towels. Disgusting!",
        "Personel — kaba resepsiyon": "The front desk staff was incredibly rude and refused to help us with our problem.",
        "Teknik — bozuk klima ve TV": "The air conditioning was broken and the TV remote did not work at all.",
        "Gurultu — yuksek muzik, uyuyamadik": "Couldn't sleep all night because of loud music and partying in the hallway until 4 AM.",
        "Yemek — berbat kahvalti": "The breakfast was terrible. Cold eggs, stale bread, and the coffee was awful.",
        "Wi-Fi — yavas ve kopuyor": "The wifi kept dropping every few minutes. Completely unusable for work.",
        "Fatura — cift ucretlendirme": "They charged us twice for the room and added a hidden resort fee nobody mentioned at check-in.",
        "Rezervasyon — iptal edilmis": "Our reservation was canceled the day we arrived. The hotel was overbooked and offered no help!",
        "Coklu — kirli + kaba + wifi": "The room was dirty and smelly, the staff was extremely rude, and the wifi was completely unusable.",
        "Olumsuzluk testi — temiz (pozitif)": "The room was not dirty at all. The staff was not rude. Everything was perfectly clean and great.",
    }

    selected = st.selectbox("Hazir bir ornek secin:", list(EXAMPLES.keys()))

    user_text = st.text_area(
        "Otel sikayetini girin (Ingilizce):",
        value=EXAMPLES[selected],
        height=120,
        placeholder="e.g. The room was dirty and the staff was very rude...",
    )

    classify_btn = st.button(
        "🔍 Siniflandir", type="primary", use_container_width=True,
    )

    if classify_btn and user_text.strip():
        result = classify_complaint(user_text, kb)

        st.divider()

        if result["matched_categories"]:
            cats_display = "  ".join(
                f"{tr_icon(c)} **{tr_name(c)}**"
                for c in result["matched_categories"]
            )
            st.success(f"**Tespit edilen kategoriler:** {cats_display}")
        else:
            st.warning(
                "Hicbir sikayet kategorisi eslesemedi. **Diger** olarak siniflandirildi.  \n"
                "Bu durum, metnin bilinen anahtar kelimeleri icermediginde olusur."
            )

        m_cols = st.columns(4)
        m_cols[0].metric("Ana Kategori", tr_name(result["final_category"]))
        m_cols[1].metric("Bulunan Kategori", len(result["matched_categories"]))
        m_cols[2].metric("Calisan Kural", len(result["matched_rules"]))
        best_score = max(result["scores"].values()) if result["scores"] else 0
        m_cols[3].metric("En Yuksek Guven", f"{best_score:.0%}")

        tab_scores, tab_evidence, tab_rules, tab_raw = st.tabs(
            ["Guven Puanlari", "Kanitlar", "Calisan Kurallar", "Ham Veri (JSON)"]
        )

        with tab_scores:
            if result["scores"]:
                score_data = sorted(result["scores"].items(),
                                    key=lambda x: x[1], reverse=True)
                fig = go.Figure(go.Bar(
                    x=[s for _, s in score_data],
                    y=[tr_name(c) for c, _ in score_data],
                    orientation="h",
                    marker_color=[CATEGORY_COLORS.get(c, "#6c757d")
                                  for c, _ in score_data],
                    text=[result["confidence_levels"][c] for c, _ in score_data],
                    textposition="auto",
                ))
                fig.update_layout(
                    xaxis_title="Guven Puani",
                    height=max(200, len(score_data) * 55 + 80),
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_range=[0, 1.1],
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Gosterilecek puan yok.")

        with tab_evidence:
            ev1, ev2 = st.columns(2)
            with ev1:
                st.markdown("**Eslesen Nesneler** *(metinde bulunan yer/esya)*")
                if result["matched_objects"]:
                    for term, cset in sorted(set(result["matched_objects"])):
                        st.markdown(f"- `{term}` ← *{cset}*")
                else:
                    st.caption("Nesne terimi bulunamadi.")
            with ev2:
                st.markdown("**Eslesen Sorunlar** *(metinde bulunan problem ifadesi)*")
                if result["matched_issues"]:
                    for term, cset in sorted(set(result["matched_issues"])):
                        st.markdown(f"- `{term}` ← *{cset}*")
                else:
                    st.caption("Sorun terimi bulunamadi.")

        with tab_rules:
            if result["matched_rules"]:
                for rule in kb["rules"]:
                    if rule["id"] in result["matched_rules"]:
                        st.markdown(
                            f"**{rule['id']}** — {rule['description']}  \n"
                            f"Nesneler: `{', '.join(rule['objects'])}`  |  "
                            f"Sorunlar: `{', '.join(rule['issues'])}`  |  "
                            f"Oncelik: {rule['priority']}"
                        )
            else:
                st.caption("Hicbir kural calismadi.")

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

    elif classify_btn:
        st.warning("Lutfen once bir sikayet metni girin.")
    else:
        st.info(
            "Yukaridaki listeden bir ornek secin veya kendi cumlenizi yazin, "
            "ardindan **Siniflandir** butonuna basin."
        )


# ==================================================================
# SAYFA: Sistem Paneli
# ==================================================================
elif page == "Sistem Paneli":
    st.header("📊 Raporlama & Analiz Paneli")

    def stats(df):
        t = len(df)
        o = (df["final_category"] == "other").sum()
        return {
            "total": t, "matched": t - o, "other": o,
            "single": (df["num_categories"] == 1).sum(),
            "multi":  (df["num_categories"] > 1).sum(),
        }

    def cat_freq(df):
        counter = Counter()
        for cats_str in df["predicted_categories"]:
            for c in str(cats_str).split(", "):
                if c and c != "other":
                    counter[c] += 1
        return counter

    st_ = stats(v2_df)
    v2c = cat_freq(v2_df)
    all_cats = sorted(v2c.keys())

    # ── KPI Row ──────────────────────────────────────────────────
    st.subheader("Genel Bakis")

    kpi = st.columns(5)
    kpi[0].metric("Toplam Sikayet", f"{st_['total']:,}")
    kpi[1].metric("Siniflandirilan", f"{st_['matched']:,}")
    kpi[2].metric("Kapsam Orani", f"%{st_['matched']/st_['total']*100:.1f}")
    kpi[3].metric("Tek Etiketli", f"{st_['single']:,}")
    kpi[4].metric("Coklu Etiketli", f"{st_['multi']:,}")

    st.divider()

    # ── Coverage Gauge + Pie ─────────────────────────────────────
    st.subheader("Kapsam Performansi")
    g1, g2 = st.columns(2)

    with g1:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=st_["matched"] / st_["total"] * 100,
            number={"suffix": "%", "font": {"size": 48}},
            title={"text": "Kapsam Orani"},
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

    with g2:
        pie_data = pd.DataFrame({
            "Tur": ["Tek Kategori", "Coklu Kategori", "Siniflandirilamayan"],
            "Sayi": [st_["single"], st_["multi"], st_["other"]],
        })
        fig_pie = px.pie(
            pie_data, values="Sayi", names="Tur",
            color="Tur",
            color_discrete_map={
                "Tek Kategori": "#0d6efd",
                "Coklu Kategori": "#198754",
                "Siniflandirilamayan": "#adb5bd",
            },
            title="Siniflandirma Tipi Dagilimi",
            hole=0.45,
        )
        fig_pie.update_traces(textinfo="percent+value")
        fig_pie.update_layout(height=300, margin=dict(t=40, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()

    # ── Departman Bazli Analiz ───────────────────────────────────
    st.subheader("Departman Bazli Sikayet Analizi")

    final_counts = v2_df["final_category"].value_counts()
    cat_order = [c for c in final_counts.index if c != "other"]

    d1, d2 = st.columns(2)

    with d1:
        fig_dept = go.Figure(go.Bar(
            x=[final_counts.get(c, 0) for c in cat_order],
            y=[f"{tr_icon(c)} {tr_name(c)}" for c in cat_order],
            orientation="h",
            marker_color=[CATEGORY_COLORS.get(c, "#6c757d") for c in cat_order],
            text=[final_counts.get(c, 0) for c in cat_order],
            textposition="outside",
        ))
        fig_dept.update_layout(
            title="Kategori Bazinda Sikayet Sayisi",
            height=400, yaxis=dict(autorange="reversed"),
            xaxis_title="Sikayet Sayisi",
            margin=dict(t=40, b=10, l=10, r=40),
        )
        st.plotly_chart(fig_dept, use_container_width=True)

    with d2:
        total_classified = sum(final_counts.get(c, 0) for c in cat_order)
        pct_vals = [final_counts.get(c, 0) / total_classified * 100
                    for c in cat_order]
        fig_pct = go.Figure(go.Bar(
            x=pct_vals,
            y=[f"{tr_icon(c)} {tr_name(c)}" for c in cat_order],
            orientation="h",
            marker_color=[CATEGORY_COLORS.get(c, "#6c757d") for c in cat_order],
            text=[f"%{v:.1f}" for v in pct_vals],
            textposition="outside",
        ))
        fig_pct.update_layout(
            title="Kategori Yuzdelik Dagilimi",
            height=400, yaxis=dict(autorange="reversed"),
            xaxis_title="Yuzde (%)", xaxis_range=[0, max(pct_vals) * 1.2],
            margin=dict(t=40, b=10, l=10, r=40),
        )
        st.plotly_chart(fig_pct, use_container_width=True)

    st.divider()

    # ── Treemap ──────────────────────────────────────────────────
    st.subheader("Sikayet Kategorisi Agac Haritasi")

    treemap_data = []
    for c in cat_order:
        treemap_data.append({
            "Kategori": tr_name(c),
            "Sayi": final_counts.get(c, 0),
        })
    treemap_df = pd.DataFrame(treemap_data)

    fig_tree = px.treemap(
        treemap_df, path=["Kategori"], values="Sayi",
        color="Sayi",
        color_continuous_scale=["#d4edda", "#28a745", "#155724"],
    )
    fig_tree.update_traces(
        textinfo="label+value+percent root",
        textfont_size=14,
    )
    fig_tree.update_layout(
        height=400, margin=dict(t=10, b=10, l=10, r=10),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig_tree, use_container_width=True)

    st.divider()

    # ── Radar + Box Plot ─────────────────────────────────────────
    st.subheader("Departman Profili")

    r1, r2 = st.columns(2)

    with r1:
        radar_vals = [v2c.get(c, 0) for c in all_cats]
        radar_labels = [tr_name(c) for c in all_cats]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=radar_vals + [radar_vals[0]],
            theta=radar_labels + [radar_labels[0]],
            fill="toself",
            fillcolor="rgba(13,110,253,0.15)",
            line_color="#0d6efd",
            name="Sikayet Dagilimi",
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            title="Kategori Radar Grafigi",
            height=420, margin=dict(t=60, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with r2:
        conf_data = []
        for _, row in v2_df.iterrows():
            scores_str = str(row["scores"])
            cat = row["final_category"]
            if cat == "other" or scores_str == "{}":
                continue
            try:
                scores_dict = eval(scores_str)
                best = max(scores_dict.values())
                conf_data.append({"Kategori": tr_name(cat), "Guven": best, "id": cat})
            except Exception:
                continue

        if conf_data:
            conf_df = pd.DataFrame(conf_data)
            fig_box = px.box(
                conf_df, x="Kategori", y="Guven",
                color="Kategori",
                color_discrete_map={
                    tr_name(c): CATEGORY_COLORS[c] for c in CATEGORY_COLORS
                },
                title="Kategori Bazinda Guven Puani Dagilimi",
            )
            fig_box.update_layout(
                height=420, showlegend=False,
                xaxis_tickangle=-35,
                margin=dict(t=60, b=20),
                yaxis_title="Guven Puani",
            )
            st.plotly_chart(fig_box, use_container_width=True)

    st.divider()

    # ── Funnel Chart ─────────────────────────────────────────────
    st.subheader("Siniflandirma Hunisi")

    fig_funnel = go.Figure(go.Funnel(
        y=["Toplam Sikayet", "Siniflandirilan", "Tek Etiketli",
           "Coklu Etiketli", "Siniflandirilamayan"],
        x=[st_["total"], st_["matched"], st_["single"],
           st_["multi"], st_["other"]],
        textinfo="value+percent initial",
        marker_color=["#0d6efd", "#198754", "#20c997", "#fd7e14", "#adb5bd"],
        connector_line_color="#dee2e6",
    ))
    fig_funnel.update_layout(
        height=350, margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_funnel, use_container_width=True)

    st.divider()

    # ── Co-occurrence ────────────────────────────────────────────
    st.subheader("Coklu Etiket Birlestirme Analizi")
    st.markdown(
        "Bir sikayet birden fazla kategori aldiginda, "
        "hangi kategoriler birlikte gorunuyor?"
    )

    multi_df = v2_df[v2_df["num_categories"] > 1]
    pair_counter = Counter()
    for cats_str in multi_df["predicted_categories"]:
        parts = sorted([c.strip() for c in str(cats_str).split(",") if c.strip()])
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                pair_counter[(parts[i], parts[j])] += 1

    if pair_counter:
        top_pairs = pair_counter.most_common(12)
        pair_labels = [f"{tr_name(a)} + {tr_name(b)}" for (a, b), _ in top_pairs]
        pair_vals = [cnt for _, cnt in top_pairs]

        fig_pairs = go.Figure(go.Bar(
            x=pair_vals, y=pair_labels,
            orientation="h",
            marker_color="#6f42c1",
            text=pair_vals, textposition="auto",
        ))
        fig_pairs.update_layout(
            title="En Sik Birlikte Gorulen Kategori Ciftleri",
            height=max(300, len(top_pairs) * 35 + 80),
            yaxis=dict(autorange="reversed"),
            xaxis_title="Birlikte Gorunme Sayisi",
            margin=dict(t=40, b=10, l=10),
        )
        st.plotly_chart(fig_pairs, use_container_width=True)

    st.divider()

    # ── Summary Table ────────────────────────────────────────────
    st.subheader("Ozet Rapor Tablosu")

    summary_rows = []
    for c in cat_order:
        cat_df = v2_df[v2_df["final_category"] == c]
        summary_rows.append({
            "Kategori": f"{tr_icon(c)} {tr_name(c)}",
            "Sikayet Sayisi": len(cat_df),
            "Oran (%)": f"%{len(cat_df) / len(v2_df) * 100:.1f}",
            "Ort. Etiket Sayisi": f"{cat_df['num_categories'].mean():.1f}",
            "Toplam Esleme": v2c.get(c, 0),
        })
    summary_table = pd.DataFrame(summary_rows)
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

    st.divider()

    # ── Test Suite Metrics ───────────────────────────────────────
    st.subheader("Dogruluk Metrikleri (Test Paketi)")
    st.markdown(
        "Asagidaki metrikler, **17 elle hazirlanmis test cumlesine** "
        "karsi hesaplanmistir. Her test cumlesinin beklenen kategorisi "
        "onceden belirlenmistir; sistemin tahminleri bu beklentilerle karsilastirilir."
    )

    TEST_SUITE = [
        ("The bathroom was absolutely filthy. There was mold in the shower and hair on the towels.", ["housekeeping"]),
        ("The front desk staff was incredibly rude and refused to help us with our problem.", ["staff"]),
        ("The air conditioning was broken and the TV remote did not work at all.", ["maintenance"]),
        ("We could not sleep at all because of loud music and partying in the hallway until 4 AM.", ["noise"]),
        ("The breakfast buffet was terrible. Cold eggs, stale bread, and the coffee was awful.", ["food"]),
        ("The wifi was extremely slow and kept dropping every five minutes. Completely unusable.", ["wifi"]),
        ("They charged my credit card twice and added a hidden resort fee nobody mentioned.", ["billing"]),
        ("The room was dirty and smelly, the staff was rude, and the wifi didn't work.", ["housekeeping", "staff", "wifi"]),
        ("Thin walls, could hear everything. The bed was uncomfortable and the shower was leaking.", ["comfort", "maintenance", "noise"]),
        ("The room was not dirty at all. Everything was perfectly clean.", []),
        ("The staff was not rude. In fact, they were very friendly and helpful.", []),
        ("For 300 dollars a night I expected much more. This place was a complete dump.", ["housekeeping"]),
        ("The hotel has seen better days. Everything felt old and worn out.", ["maintenance"]),
        ("Roaches everywhere! Worst experience ever!", ["housekeeping"]),
        ("Bad.", []),
        ("Our reservation was canceled the day we arrived. The front desk said they were overbooked and offered no help.", ["reservation"]),
        ("The room was freezing cold because the heater was broken. Couldn't sleep all night.", ["comfort", "maintenance", "noise"]),
    ]

    ALL_CATS = sorted(kb["categories"].keys())

    test_results = []
    for text, expected in TEST_SUITE:
        result = classify_complaint(text, kb)
        predicted = result["matched_categories"]
        test_results.append((text, expected, predicted))

    tp_cat = Counter()
    fp_cat = Counter()
    fn_cat = Counter()
    tn_cat = Counter()

    for _, expected, predicted in test_results:
        exp_set = set(expected)
        pred_set = set(predicted)
        for c in ALL_CATS:
            in_exp = c in exp_set
            in_pred = c in pred_set
            if in_exp and in_pred:
                tp_cat[c] += 1
            elif not in_exp and in_pred:
                fp_cat[c] += 1
            elif in_exp and not in_pred:
                fn_cat[c] += 1
            else:
                tn_cat[c] += 1

    total_tp = sum(tp_cat.values())
    total_fp = sum(fp_cat.values())
    total_fn = sum(fn_cat.values())

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                if (micro_precision + micro_recall) > 0 else 0)

    exact_match = sum(1 for _, exp, pred in test_results if set(exp) == set(pred))
    exact_match_pct = exact_match / len(test_results) * 100

    # Metric explanation
    with st.expander("Bu metrikler ne anlama geliyor?", expanded=True):
        st.markdown(
            "| Metrik | Aciklama |\n"
            "|---|---|\n"
            "| **Precision (Kesinlik)** | Sistemin sikayet oldugu tespit ettigi sonuclarin kaci gercekten sikayet? "
            "Yuksek precision = az **yanlis pozitif** (false positive). |\n"
            "| **Recall (Duyarlilik)** | Gercek sikayetlerin kaci sistem tarafindan yakalandi? "
            "Yuksek recall = az **kacirilan sikayet** (false negative). |\n"
            "| **F1 Skoru** | Precision ve Recall'un **harmonik ortalamasi**. "
            "Ikisi arasinda denge kurar; tek bir kalite gostergesidir. |\n"
            "| **Exact Match** | Test cumlesinin **tum beklenen kategorileri** birebir dogru tahmin edildi mi? "
            "En katı metrik. |"
        )

    mk = st.columns(4)
    mk[0].metric("Precision (Kesinlik)", f"%{micro_precision*100:.1f}")
    mk[1].metric("Recall (Duyarlilik)", f"%{micro_recall*100:.1f}")
    mk[2].metric("F1 Skoru", f"%{micro_f1*100:.1f}")
    mk[3].metric("Exact Match", f"%{exact_match_pct:.0f} ({exact_match}/{len(test_results)})")

    st.divider()

    # ── Per-category metrics table ───────────────────────────────
    st.markdown("**Kategori Bazinda Metrikler**")

    cat_metrics_rows = []
    for c in ALL_CATS:
        tp = tp_cat[c]
        fp = fp_cat[c]
        fn = fn_cat[c]
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec and rec and (prec + rec) > 0) else None
        cat_metrics_rows.append({
            "Kategori": f"{tr_icon(c)} {tr_name(c)}",
            "TP": tp, "FP": fp, "FN": fn,
            "Precision": f"%{prec*100:.0f}" if prec is not None else "—",
            "Recall": f"%{rec*100:.0f}" if rec is not None else "—",
            "F1": f"%{f1*100:.0f}" if f1 is not None else "—",
        })
    cat_metrics_df = pd.DataFrame(cat_metrics_rows)
    st.dataframe(cat_metrics_df, use_container_width=True, hide_index=True)

    st.caption(
        "**TP** = Dogru Pozitif (gercek sikayet, dogru tahmin) · "
        "**FP** = Yanlis Pozitif (sikayet degil ama sistem sikayet dedi) · "
        "**FN** = Yanlis Negatif (gercek sikayet ama sistem kacirdi)"
    )

    st.divider()

    # ── Confusion Matrix ─────────────────────────────────────────
    st.markdown("**Confusion Matrix (Hata Matrisi)**")
    st.markdown(
        "Asagidaki matris, her kategori icin sistemin **dogru ve yanlis** "
        "tahminlerini gosterir. Satir = **gercek** (beklenen), Sutun = **tahmin** (sistem)."
    )

    cm_labels = [tr_name(c) for c in ALL_CATS]
    n_cats = len(ALL_CATS)
    cm = [[0] * n_cats for _ in range(n_cats)]

    for _, expected, predicted in test_results:
        for ec in expected:
            if ec in ALL_CATS:
                ei = ALL_CATS.index(ec)
                if ec in predicted:
                    cm[ei][ei] += 1
                else:
                    pass
        for pc in predicted:
            if pc in ALL_CATS and pc not in expected:
                pi = ALL_CATS.index(pc)
                for ec in expected:
                    if ec in ALL_CATS:
                        ei = ALL_CATS.index(ec)
                        cm[ei][pi] += 1

    has_activity = [i for i in range(n_cats)
                    if any(cm[i][j] > 0 for j in range(n_cats))
                    or any(cm[j][i] > 0 for j in range(n_cats))
                    or tp_cat[ALL_CATS[i]] > 0]
    active_cats = [ALL_CATS[i] for i in has_activity]
    active_labels = [tr_name(c) for c in active_cats]
    n_active = len(active_cats)

    cm_active = [[0] * n_active for _ in range(n_active)]
    for ri, oi in enumerate(has_activity):
        for ci, oj in enumerate(has_activity):
            cm_active[ri][ci] = cm[oi][oj]
    for ri, oi in enumerate(has_activity):
        cm_active[ri][ri] = tp_cat[ALL_CATS[oi]]

    import numpy as np
    cm_array = np.array(cm_active)

    fig_cm = go.Figure(go.Heatmap(
        z=cm_array,
        x=active_labels,
        y=active_labels,
        colorscale=[[0, "#f8f9fa"], [0.5, "#74b9ff"], [1, "#0056b3"]],
        text=cm_array,
        texttemplate="%{text}",
        textfont_size=14,
        hovertemplate="Gercek: %{y}<br>Tahmin: %{x}<br>Sayi: %{z}<extra></extra>",
        showscale=False,
    ))
    fig_cm.update_layout(
        xaxis_title="Tahmin Edilen Kategori",
        yaxis_title="Gercek Kategori",
        height=max(350, n_active * 45 + 120),
        yaxis=dict(autorange="reversed"),
        margin=dict(t=10, b=10, l=10),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.caption(
        "Koselerde (diagonal) yuksek degerler iyidir — dogru tahminleri gosterir. "
        "Kosegenin disindaki degerler **karisimlari** (yanlislari) gosterir."
    )

    st.divider()

    # ── Test case details ────────────────────────────────────────
    st.markdown("**Test Paketindeki Tum Sonuclar**")

    for i, (text, expected, predicted) in enumerate(test_results, 1):
        exp_set = set(expected)
        pred_set = set(predicted)
        match = exp_set == pred_set
        partial = not match and (exp_set & pred_set)
        if match:
            icon = "✅"
        elif partial:
            icon = "⚠️"
        else:
            icon = "❌"

        preview = text[:80] + "..." if len(text) > 80 else text
        with st.expander(f"{icon} T{i:02d}: {preview}"):
            st.markdown(f"**Metin:** {text}")
            exp_display = ", ".join(tr_name(c) for c in expected) or "*(bos — sikayet degil)*"
            pred_display = ", ".join(tr_name(c) for c in predicted) or "*(bos)*"
            st.markdown(f"**Beklenen:** {exp_display}")
            st.markdown(f"**Tahmin:** {pred_display}")
            if match:
                st.success("Tam esleme")
            elif partial:
                st.warning("Kismi esleme — bazi kategoriler kacirild veya fazladan eklendi")
            else:
                st.error("Eslesmedi")


# ==================================================================
# SAYFA: Bilgi Tabani
# ==================================================================
elif page == "Bilgi Tabani":
    st.header("📚 Bilgi Tabani Gezgini")
    st.markdown(
        "Sistemin karar vermek icin kullandigi tum kavramlar, "
        "terimler ve kurallar asagida listelenmistir."
    )

    kb_t0, kb_t1, kb_t2, kb_t3, kb_t4 = st.tabs([
        "Sistemin Beyni: Nasil Dusunur?",
        "Kategoriler & Kurallar",
        "Nesne Kavramlari",
        "Sorun Kavramlari",
        "Akilli Dil Analizi",
    ])

    # ── TAB 0: Sistemin Beyni ────────────────────────────────────
    with kb_t0:
        st.subheader("Siniflandirma Motoru Nasil Calisir?")
        st.markdown(
            "Bu bolum, sistemin bir misafir yorumunu **bastan sona** nasil "
            "isledigini, **kural degerlendirme** ve **guven puanlama** "
            "mantigi dahil, adim adim aciklar."
        )

        st.divider()
        st.markdown("### Adim 1: On Isleme")
        st.markdown(
            "Metin once temizlenir: **kucuk harfe** cevrilir, **noktalama** "
            "kaldirilir, **bosluklar** normalize edilir. Amac: farkli yazim "
            "bicimlerinin ayni terimi eslestirmesidir."
        )
        st.code(
            '"The Bathroom was FILTHY!!!" → "the bathroom was filthy"',
            language=None,
        )

        st.divider()
        st.markdown("### Adim 2: Kavram Tarama (Concept Scanning)")
        st.markdown(
            "Temizlenmis metin uzerinde iki tur terim aranir:\n\n"
            "- **Nesne terimleri** — misafirin bahsettigi yer, esya veya hizmet  \n"
            "  *Ornek:* `bathroom`, `staff`, `wifi`, `elevator`\n"
            "- **Sorun terimleri** — olumsuz durum veya problem ifadesi  \n"
            "  *Ornek:* `dirty`, `rude`, `broken`, `slow`\n\n"
            "Her terim, ait oldugu **kavram kumesine** (concept set) kaydedilir. "
            "Ornegin `bathroom` → `BATHROOM_OBJECTS`, `dirty` → `NEGATIVE_CLEANLINESS`."
        )
        st.info(
            '**Ornek metin:** *"the bathroom was dirty and the staff was rude"*\n\n'
            "| Bulunan terim | Tur | Kavram Kumesi |\n"
            "|---|---|---|\n"
            "| bathroom | Nesne | BATHROOM_OBJECTS |\n"
            "| staff | Nesne | STAFF_OBJECTS |\n"
            "| dirty | Sorun | NEGATIVE_CLEANLINESS |\n"
            "| rude | Sorun | NEGATIVE_BEHAVIOR |"
        )

        st.divider()
        st.markdown("### Adim 3: Olumsuzluk Kontrolu (Negation)")
        st.markdown(
            'Eger bir sorun teriminin **oncesinde** `not`, `never`, `dont` gibi '
            "bir olumsuzluk sozcugu varsa, o terim **iptal edilir** ve "
            "siniflandirmaya dahil edilmez. Boylece yanlis pozitifler onlenir."
        )

        neg_window = kb["concepts"]["negation_window"]
        st.markdown(
            f"Sistem bir olumsuzluk sozcugu buldugunda, o sozcukten **sonraki "
            f"{neg_window} kelimeyi** \"tehlikeli bolge\" olarak isaretler. "
            f"Bu bolgeye dusen sorun terimleri iptal edilir."
        )

        col_neg1, col_neg2 = st.columns(2)
        with col_neg1:
            st.error(
                '**Iptal edilir:**  \n'
                '*"The room was **not** dirty"*  \n\n'
                '```\n'
                '"The  room  was  not  dirty"\n'
                '  0     1     2    3     4\n'
                '```\n'
                '"not" → pozisyon 3  \n'
                f'Tehlikeli bolge: pozisyon 4, 5, 6  \n'
                '"dirty" → pozisyon 4 → bolgenin **ICINDE** → **IPTAL**'
            )
        with col_neg2:
            st.success(
                '**Iptal edilmez:**  \n'
                '*"I was **not** happy but the room was dirty"*  \n\n'
                '```\n'
                '"I  was  not  happy  but  the  room  was  dirty"\n'
                ' 0   1    2     3     4    5    6     7     8\n'
                '```\n'
                '"not" → pozisyon 2  \n'
                f'Tehlikeli bolge: pozisyon 3, 4, 5  \n'
                '"dirty" → pozisyon 8 → bolgenin **DISINDA** → **GECERLI**'
            )

        st.markdown(
            f"**Neden {neg_window} kelime?** Ingilizce'de tipik olumsuzlama kaliplari "
            f"genelde 1-3 kelime icinde tamamlanir: "
            f'*"not dirty"* (1), *"not very clean"* (2), *"not at all dirty"* (3). '
            f"Daha uzak mesafedeki sorun terimleri genellikle farkli bir baglamda "
            f"kullanilir ve gercek sikayeti ifade eder."
        )

        st.divider()
        st.markdown("### Adim 4: Kural Degerlendirme (IF-THEN Rules)")
        st.markdown(
            "Bulunan nesne ve sorun terimleri, bilgi tabanindaki **kurallara** "
            "karsi degerlendirilir. Her kural su formatta tanimlanir:"
        )
        st.code(
            "IF  nesne ∈ {ROOM_OBJECTS, BATHROOM_OBJECTS}\n"
            "AND sorun ∈ {NEGATIVE_CLEANLINESS}\n"
            "THEN kategori = Temizlik / Kat Hizmetleri",
            language=None,
        )
        st.markdown(
            "Bir kuralin **calismasi** icin:\n\n"
            "1. Metinde, kuralin **nesne kumelerinden en az birinde** tanimlanan "
            "bir terim bulunmali\n"
            "2. Metinde, kuralin **sorun kumelerinden en az birinde** tanimlanan "
            "bir terim bulunmali\n"
            "3. Bu terimlerin **ikisi de** olumsuzluk tarafindan iptal edilmemis olmali\n\n"
            "Her iki kosul saglandiginda kural **calisiyor** ve ilgili "
            "kategori aktif oluyor. **Birden fazla kural** ayni anda calisabilir "
            "→ **coklu etiketli** siniflandirma."
        )

        st.info(
            '**Ornek:** *"the bathroom was dirty and the staff was rude"*\n\n'
            "- **R01** calisti: `bathroom` ∈ BATHROOM_OBJECTS + `dirty` ∈ NEGATIVE_CLEANLINESS → **Temizlik**\n"
            "- **R03** calisti: `staff` ∈ STAFF_OBJECTS + `rude` ∈ NEGATIVE_BEHAVIOR → **Personel Davranisi**\n\n"
            "Sonuc: Yorum **2 kategoriye** birden atandi."
        )

        st.divider()
        st.markdown("### Adim 5: Guven Puani Hesaplama")
        st.markdown(
            "Her calisan kural icin bir **guven puani** hesaplanir. "
            "Bu puan, siniflandirmanin ne kadar **emin** oldugunu gosterir."
        )
        st.markdown(
            "Bu formul bu proje icin **ozel olarak tasarlanmistir**. "
            "Standart bir kutuphane formulu degildir — mantigi sudur: "
            "ne kadar cok terim eslesirse ve sikayet ne kadar sert bir dilde "
            "yazilmissa, guven o kadar yuksek olur. Normalizasyon tavan degeri "
            "(30) deneysel olarak belirlenmistir."
        )

        st.markdown("**Formul:**")
        st.latex(
            r"\text{Ham Puan} = (\text{Eslesen nesne sayisi} + \text{Eslesen sorun sayisi}) "
            r"\times \text{Kural onceligi} + \text{Siddet belirteci sayisi} \times 2"
        )
        st.latex(
            r"\text{Guven Puani} = \min\!\left(\frac{\text{Ham Puan}}{30},\; 1.0\right)"
        )

        st.markdown(
            "**Kural onceligi (priority):** Her kural 1-10 arasi bir oncelik degerine "
            "sahiptir. Belirgin, keskin kurallar (orn. oda + kirlilik) **10** oncelik alir."
        )
        st.markdown(
            '**Siddet belirtecleri (amplifiers):** *"worst ever"*, *"never again"*, '
            '*"nightmare"* gibi ifadeler metinde bulunursa ham puana **+2** eklenir '
            "(her biri icin)."
        )

        st.markdown("**Guven seviyeleri:**")
        lev1, lev2, lev3 = st.columns(3)
        lev1.success("**HIGH** (Yuksek)  \nPuan >= 0.60")
        lev2.warning("**MEDIUM** (Orta)  \nPuan 0.30 - 0.59")
        lev3.error("**LOW** (Dusuk)  \nPuan < 0.30")

        st.divider()
        st.markdown("### Canli Hesaplama Ornegi")

        ex_mild = '*"The room was dirty"*'
        ex_severe = '*"The room was filthy and disgusting. Stains on the sheets, mold in the shower. Absolute nightmare."*'

        ex1, ex2 = st.columns(2)
        with ex1:
            st.markdown(f"**Hafif sikayet:** {ex_mild}")
            st.markdown(
                "- Nesne: `room` (1 adet)\n"
                "- Sorun: `dirty` (1 adet)\n"
                "- Siddet belirteci: yok\n"
                "- Ham puan: (1+1) × 10 + 0 = **20**\n"
                "- Guven: 20/30 = **%66.7** → HIGH"
            )
        with ex2:
            st.markdown(f"**Agir sikayet:** {ex_severe}")
            st.markdown(
                "- Nesne: `room`, `sheets`, `shower` (3 adet)\n"
                "- Sorun: `filthy`, `disgusting`, `stains`, `mold` (4 adet)\n"
                "- Siddet belirteci: `nightmare` (1 adet)\n"
                "- Ham puan: (3+4) × 10 + 1×2 = **72**\n"
                "- Guven: min(72/30, 1.0) = **%100** → HIGH"
            )

        st.divider()
        st.markdown("### Adim 6: Sonuc Ciktisi")
        st.markdown(
            "Son adimda, en yuksek guven puanina sahip kategori **ana kategori** "
            "olarak secilir. Tum calisan kurallar, eslesen terimler ve "
            "aciklamalar da sonuca dahil edilir. Bu sayede **her karar "
            "tamamen izlenebilir ve aciklanabilir** olur."
        )

    # ── TAB 1: Kategoriler & Kurallar ────────────────────────────
    with kb_t1:
        st.subheader("Sikayet Kategorileri")
        for cid, cat in kb["categories"].items():
            with st.expander(f"{tr_icon(cid)}  {tr_name(cid)}"):
                st.write(cat["description"])
                related = [r for r in kb["rules"] if r["category"] == cid]
                if related:
                    st.markdown("**Bu kategoriye ait kurallar:**")
                    for r in related:
                        st.markdown(
                            f"- **{r['id']}** (oncelik {r['priority']}): "
                            f"{r['description']}"
                        )

    # ── TAB 2: Nesne Kavramlari ──────────────────────────────────
    with kb_t2:
        st.subheader("Nesne Kavram Kumeleri")
        st.caption(
            "Nesneler, misafirlerin bahsettigi fiziksel esya, mekan veya "
            "hizmetlerdir. Tek basina sikayet gostermez — bir sorunla birlikte olmasi gerekir."
        )
        for name, terms in kb["concepts"]["objects"].items():
            with st.expander(f"{name} ({len(terms)} terim)"):
                st.write(", ".join(sorted(terms)))

    # ── TAB 3: Sorun Kavramlari ──────────────────────────────────
    with kb_t3:
        st.subheader("Sorun Kavram Kumeleri")
        st.caption(
            "Sorunlar, problem tanimlari ve olumsuz durumlardir. "
            "Bir kurali tetiklemek icin bir nesneyle birlikte bulunmalidir."
        )
        for name, terms in kb["concepts"]["issues"].items():
            with st.expander(f"{name} ({len(terms)} terim)"):
                st.write(", ".join(sorted(terms)))

    # ── TAB 4: Akilli Dil Analizi ────────────────────────────────
    with kb_t4:
        st.markdown(
            "Sistem sadece anahtar kelime aramaz — metni **anlamli sekilde** "
            "yorumlamak icin iki ozel mekanizma kullanir:"
        )

        st.subheader("1. Siddet Belirtecleri (Amplifiers)")
        st.markdown(
            "Bunlar bir sikayetin **ciddiyetini arttiran** ifadelerdir. "
            "Eger metinde bu ifadelerden biri geciyorsa, sistemin verdigi "
            "**guven puani yukselir** — yani sikayet daha kesin olarak siniflandirilir."
        )
        st.info(
            '**Ornek:** *"The room was dirty"* → normal sikayet.  \n'
            '*"The room was dirty, **worst ever**, **never again**"* '
            "→ siddet belirtecleri guven puanini arttirir (+2 puan / belirtec)."
        )
        amp_sorted = sorted(kb["concepts"]["amplifiers"])
        cols_amp = st.columns(4)
        per_col = len(amp_sorted) // 4 + 1
        for i, col in enumerate(cols_amp):
            chunk = amp_sorted[i * per_col:(i + 1) * per_col]
            col.markdown("\n".join(f"- `{t}`" for t in chunk))

        st.divider()

        st.subheader("2. Olumsuzluk Algilama (Negation Detection)")
        st.markdown(
            "Bu mekanizma **yanlis pozitifleri** onler. Bir misafir "
            '*"The room was **not** dirty"* dediginde, sikayet **degildir**. '
            "Sistem asagidaki olumsuzluk sozcuklerini tanir ve yakinindaki "
            "sorun terimlerini **devre disi birakir**."
        )
        st.info(
            '**Ornek:** *"The staff was **not** rude at all"* → '
            '"rude" kelimesi bulunur ama "not" olumsuzlugu yakalayip '
            "**Personel Davranisi** kategorisini **tetiklemez**."
        )

        neg_sorted = sorted(kb["concepts"]["negation_cues"])
        st.markdown("**Taninan olumsuzluk sozcukleri:**")
        st.markdown("  ".join(f"`{t}`" for t in neg_sorted))

        st.markdown("")
        window = kb["concepts"]["negation_window"]
        st.markdown(
            f"**Tarama mesafesi:** Olumsuzluk sozcugu bulundugunda, "
            f"**sonraki {window} kelime** icindeki sorun terimleri iptal edilir.  \n"
            f'Yani *"not dirty room"* icinde "dirty" iptal olur, '
            f'ama *"not happy but the room was dirty"* icinde "dirty" iptal **olmaz** '
            f"cunku aralarinda {window}'ten fazla kelime vardir."
        )


# ==================================================================
# SAYFA: Veri Seti Gezgini
# ==================================================================
elif page == "Veri Seti Gezgini":
    st.header("📋 Veri Seti Gezgini")
    st.markdown(
        "Siniflandirilmis sikayet veri setini inceleyin. "
        "Kaynak: [Datafiniti Hotel Reviews — Kaggle]"
        "(https://www.kaggle.com/datasets/datafiniti/hotel-reviews/data?select=7282_1.csv)"
    )

    fc1, fc2 = st.columns(2)
    with fc1:
        cat_filter = st.multiselect(
            "Kategoriye gore filtrele",
            options=sorted(v2_df["final_category"].unique()),
            format_func=tr_name,
        )
    with fc2:
        label_filter = st.selectbox(
            "Etiket sayisi",
            ["Hepsi", "Tek (1)", "Coklu (2+)", "Siniflandirilamayan (0)"],
        )

    filtered = v2_df.copy()
    if cat_filter:
        filtered = filtered[filtered["final_category"].isin(cat_filter)]
    if label_filter == "Tek (1)":
        filtered = filtered[filtered["num_categories"] == 1]
    elif label_filter == "Coklu (2+)":
        filtered = filtered[filtered["num_categories"] > 1]
    elif label_filter == "Siniflandirilamayan (0)":
        filtered = filtered[filtered["num_categories"] == 0]

    st.caption(f"{len(v2_df)} sikayetten {len(filtered)} tanesi gosteriliyor")

    for idx, (_, row) in enumerate(filtered.head(50).iterrows()):
        full_text = str(row["original_text"])
        preview = full_text[:100] + "..." if len(full_text) > 100 else full_text
        cat_id = row["final_category"]
        color = CATEGORY_COLORS.get(cat_id, "#6c757d")

        badge = (
            f"<span style='background:{color};color:white;"
            f"padding:3px 10px;border-radius:12px;font-size:0.82em'>"
            f"{tr_icon(cat_id)} {tr_name(cat_id)}</span>"
        )

        with st.expander(f"{preview}", expanded=False):
            st.markdown(badge, unsafe_allow_html=True)
            if row["num_categories"] > 1:
                st.caption(f"Tum kategoriler: {row['predicted_categories']}")
            st.markdown("---")
            st.markdown(full_text)
            if str(row.get("matched_rules", "")) not in ("", "nan"):
                st.caption(f"Calisan kurallar: {row['matched_rules']}")
