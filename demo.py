"""
Aqua Fantasy Aquapark Hotel & Spa — Ozel Demo
Bilgi Tabanli Sistemler: Kural Tabanli Otel Sikayet Siniflandirma Motoru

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
    v1 = pd.read_csv(ROOT / "classified_complaints.csv")
    v2 = pd.read_csv(ROOT / "classified_complaints_v2.csv")
    return kb, v1, v2


kb, v1_df, v2_df = load_data()


def tr_name(cat_id):
    return CATEGORY_TR.get(cat_id, ("Diger", "❓"))[0]


def tr_icon(cat_id):
    return CATEGORY_TR.get(cat_id, ("Diger", "❓"))[1]


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hotel-building.png", width=64)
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
        "**Ders:** Bilgi Tabanli Sistemler  \n"
        "**Demo:** Aqua Fantasy Aquapark  \n"
        "Hotel & Spa"
    )


# ==================================================================
# SAYFA: Proje Tanitimi
# ==================================================================
if page == "Proje Tanitimi":
    st.title("🏨 Baglamsal Kural Tabanli Otel Sikayet Siniflandirma Sistemi")
    st.markdown("**Aqua Fantasy Aquapark Hotel & Spa — Ozel Demo**")
    st.markdown("*Sayin Onur Yapici, IT Muduru*")
    st.divider()

    st.subheader("Proje Nedir?")
    st.markdown("""
    Bu sistem, otel misafirlerinin **Ingilizce yorum ve sikayetlerini** otomatik
    olarak analiz ederek **9 farkli sikayet kategorisine** siniflandiran bir
    **kural tabanli yapay zeka** motorudur.

    Makine ogrenimi veya dis API kullanmaz — tamamen **bilgi tabani ve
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
    st.header("📊 Sistem Paneli")

    def stats(df):
        t = len(df)
        o = (df["final_category"] == "other").sum()
        return {
            "total": t, "matched": t - o, "other": o,
            "single": (df["num_categories"] == 1).sum(),
            "multi":  (df["num_categories"] > 1).sum(),
        }

    s1, s2 = stats(v1_df), stats(v2_df)

    st.subheader("v1 → v2 Karsilastirmasi")
    st.markdown(
        "Hata analizi sonrasinda bilgi tabani genisletildi. "
        "Asagida iyilestirme sonuclari:"
    )

    mc = st.columns(5)
    mc[0].metric("Toplam Sikayet", s2["total"])
    mc[1].metric("Eslesen", s2["matched"],
                 delta=f"+{s2['matched']-s1['matched']} (v1'e gore)")
    mc[2].metric("Siniflandirilamayan", s2["other"],
                 delta=f"{s2['other']-s1['other']} (v1'e gore)", delta_color="inverse")
    mc[3].metric("Tek Kategori", s2["single"],
                 delta=f"{s2['single']-s1['single']:+d}")
    mc[4].metric("Coklu Kategori", s2["multi"],
                 delta=f"{s2['multi']-s1['multi']:+d}")

    ch1, ch2 = st.columns(2)

    with ch1:
        fig_cov = go.Figure()
        fig_cov.add_trace(go.Bar(
            name="v1 (ilk)", x=["Eslesen", "Siniflandirilamayan"],
            y=[s1["matched"], s1["other"]], marker_color="#6c757d",
        ))
        fig_cov.add_trace(go.Bar(
            name="v2 (iyilestirilmis)", x=["Eslesen", "Siniflandirilamayan"],
            y=[s2["matched"], s2["other"]], marker_color="#0d6efd",
        ))
        fig_cov.update_layout(
            barmode="group", title="Kapsam: v1 vs v2",
            yaxis_title="Sikayet Sayisi", height=350,
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig_cov, use_container_width=True)

    with ch2:
        pie_data = pd.DataFrame({
            "Tur": ["Tek Kategori", "Coklu Kategori", "Siniflandirilamayan"],
            "Sayi": [s2["single"], s2["multi"], s2["other"]],
        })
        fig_pie = px.pie(
            pie_data, values="Sayi", names="Tur",
            color="Tur",
            color_discrete_map={
                "Tek Kategori": "#0d6efd",
                "Coklu Kategori": "#198754",
                "Siniflandirilamayan": "#adb5bd",
            },
            title="v2 Siniflandirma Dagilimi",
            hole=0.4,
        )
        fig_pie.update_layout(height=350, margin=dict(t=40, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Kategori Frekanslari (v1 vs v2)")

    def cat_freq(df):
        counter = Counter()
        for cats_str in df["predicted_categories"]:
            for c in str(cats_str).split(", "):
                if c and c != "other":
                    counter[c] += 1
        return counter

    v1c, v2c = cat_freq(v1_df), cat_freq(v2_df)
    all_cats = sorted(set(v1c) | set(v2c))

    fig_cats = go.Figure()
    fig_cats.add_trace(go.Bar(
        name="v1",
        y=[tr_name(c) for c in all_cats],
        x=[v1c.get(c, 0) for c in all_cats],
        orientation="h", marker_color="#6c757d",
    ))
    fig_cats.add_trace(go.Bar(
        name="v2",
        y=[tr_name(c) for c in all_cats],
        x=[v2c.get(c, 0) for c in all_cats],
        orientation="h", marker_color="#0d6efd",
    ))
    fig_cats.update_layout(
        barmode="group", height=400,
        xaxis_title="Frekans", margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_cats, use_container_width=True)

    st.subheader("v2 — Ana Kategori Dagilimi")
    final_counts = v2_df["final_category"].value_counts()
    fig_final = go.Figure(go.Bar(
        x=final_counts.values,
        y=[f"{tr_icon(c)} {tr_name(c)}" for c in final_counts.index],
        orientation="h",
        marker_color=[CATEGORY_COLORS.get(c, "#6c757d") for c in final_counts.index],
        text=final_counts.values, textposition="auto",
    ))
    fig_final.update_layout(
        height=420, yaxis=dict(autorange="reversed"),
        xaxis_title="Sikayet Sayisi", margin=dict(t=10, b=10, l=10),
    )
    st.plotly_chart(fig_final, use_container_width=True)


# ==================================================================
# SAYFA: Bilgi Tabani
# ==================================================================
elif page == "Bilgi Tabani":
    st.header("📚 Bilgi Tabani Gezgini")
    st.markdown(
        "Sistemin karar vermek icin kullandigi tum kavramlar, "
        "terimler ve kurallar asagida listelenmistir."
    )

    kb_t1, kb_t2, kb_t3 = st.tabs(
        ["Kategoriler & Kurallar", "Nesne Kavramlari", "Sorun Kavramlari"]
    )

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

    with kb_t2:
        st.subheader("Nesne Kavram Kumeleri")
        st.caption(
            "Nesneler, misafirlerin bahsettigi fiziksel esya, mekan veya "
            "hizmetlerdir. Tek basina sikayet gostermez — bir sorunla birlikte olmasi gerekir."
        )
        for name, terms in kb["concepts"]["objects"].items():
            with st.expander(f"{name} ({len(terms)} terim)"):
                st.write(", ".join(sorted(terms)))

    with kb_t3:
        st.subheader("Sorun Kavram Kumeleri")
        st.caption(
            "Sorunlar, problem tanimlari ve olumsuz durumlardir. "
            "Bir kurali tetiklemek icin bir nesneyle birlikte bulunmalidir."
        )
        for name, terms in kb["concepts"]["issues"].items():
            with st.expander(f"{name} ({len(terms)} terim)"):
                st.write(", ".join(sorted(terms)))

        st.divider()
        st.subheader("Olumsuz Guclendiriciler")
        st.write(", ".join(sorted(kb["concepts"]["amplifiers"])))
        st.subheader("Olumsuzluk Ipuclari")
        st.write(", ".join(sorted(kb["concepts"]["negation_cues"])))
        st.metric("Olumsuzluk Penceresi", f"{kb['concepts']['negation_window']} kelime")


# ==================================================================
# SAYFA: Veri Seti Gezgini
# ==================================================================
elif page == "Veri Seti Gezgini":
    st.header("📋 Veri Seti Gezgini")
    st.markdown("Siniflandirilmis sikayet veri setini (v2) inceleyin.")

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

    for _, row in filtered.head(50).iterrows():
        text_preview = str(row["original_text"])[:250]
        if len(str(row["original_text"])) > 250:
            text_preview += "..."

        cat_id = row["final_category"]
        color = CATEGORY_COLORS.get(cat_id, "#6c757d")

        with st.container(border=True):
            rc1, rc2 = st.columns([4, 1])
            with rc1:
                st.markdown(text_preview)
            with rc2:
                st.markdown(
                    f"<span style='background:{color};color:white;"
                    f"padding:4px 10px;border-radius:12px;font-size:0.85em'>"
                    f"{tr_icon(cat_id)} {tr_name(cat_id)}</span>",
                    unsafe_allow_html=True,
                )
                if row["num_categories"] > 1:
                    st.caption(f"Tumu: {row['predicted_categories']}")
