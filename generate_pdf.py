"""
Generate project documentation PDF.
Run:  python3 generate_pdf.py
"""

import json
from collections import Counter
from fpdf import FPDF

from classifier import load_knowledge_base, classify_complaint

# ── Data ─────────────────────────────────────────────────────────
kb = load_knowledge_base("improved_knowledge_base.json")

import pandas as pd
v2 = pd.read_csv("classified_complaints_v2.csv")

CATEGORY_TR = {
    "housekeeping": "Temizlik / Kat Hizmetleri",
    "maintenance":  "Bakim / Teknik Ariza",
    "staff":        "Personel Davranisi",
    "noise":        "Gurultu",
    "comfort":      "Oda Konforu",
    "billing":      "Fatura / Fiyatlandirma",
    "food":         "Yiyecek & Icecek",
    "wifi":         "Wi-Fi / Internet",
    "reservation":  "Rezervasyon / Giris Islemi",
    "other":        "Diger / Siniflandirilamadi",
}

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


# ── PDF Class ────────────────────────────────────────────────────
FONT_DIR = "/System/Library/Fonts/Supplemental/"

class PDF(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("arial", "", FONT_DIR + "Arial.ttf", uni=True)
        self.add_font("arial", "B", FONT_DIR + "Arial Bold.ttf", uni=True)
        self.add_font("arial", "I", FONT_DIR + "Arial Italic.ttf", uni=True)
        self.add_font("arial", "BI", FONT_DIR + "Arial Bold Italic.ttf", uni=True)
        self.set_auto_page_break(auto=True, margin=20)

    def header(self):
        if self.page_no() > 1:
            self.set_font("arial", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 8, "Baglamsal Kural Tabanli Otel Sikayet Siniflandirma Sistemi", align="L")
            self.cell(0, 8, f"Sayfa {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
            self.set_draw_color(200, 200, 200)
            self.line(10, self.get_y(), 200, self.get_y())
            self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("arial", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, "Doruk Rusvenli - Aqua Fantasy Aquapark Hotel & Spa Demo", align="C")

    def title_page(self):
        self.add_page()
        self.ln(50)
        self.set_font("arial", "B", 28)
        self.set_text_color(13, 110, 253)
        self.multi_cell(0, 14, "Baglamsal Kural Tabanli\nOtel Sikayet Siniflandirma\nSistemi", align="C")
        self.ln(10)
        self.set_font("arial", "", 14)
        self.set_text_color(80, 80, 80)
        self.cell(0, 10, "Proje Dokumantasyonu", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(20)
        self.set_font("arial", "", 12)
        self.set_text_color(60, 60, 60)
        self.cell(0, 8, "Aqua Fantasy Aquapark Hotel & Spa icin hazirlanmistir", align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 8, "Hazirlayan: Doruk Rusvenli", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(30)
        self.set_draw_color(13, 110, 253)
        self.set_line_width(0.5)
        self.line(60, self.get_y(), 150, self.get_y())

    def section_title(self, num, title):
        self.ln(6)
        self.set_font("arial", "B", 16)
        self.set_text_color(13, 110, 253)
        self.cell(0, 10, f"{num}. {title}", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(13, 110, 253)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)
        self.set_text_color(30, 30, 30)

    def sub_title(self, title):
        self.ln(3)
        self.set_font("arial", "B", 13)
        self.set_text_color(50, 50, 50)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
        self.set_text_color(30, 30, 30)

    def body(self, text):
        self.set_font("arial", "", 10)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def bold_body(self, text):
        self.set_font("arial", "B", 10)
        self.multi_cell(0, 6, text)
        self.set_font("arial", "", 10)
        self.ln(1)

    def bullet(self, text):
        self.set_font("arial", "", 10)
        self.cell(6, 6, chr(8226), new_x="END")
        self.multi_cell(0, 6, text)
        self.ln(1)

    def code_block(self, text):
        self.set_font("arial", "", 9)
        self.set_fill_color(240, 240, 240)
        y_start = self.get_y()
        self.multi_cell(0, 5, text, fill=True)
        self.ln(2)

    def table_header(self, widths, headers):
        self.set_font("arial", "B", 9)
        self.set_fill_color(13, 110, 253)
        self.set_text_color(255, 255, 255)
        for w, h in zip(widths, headers):
            self.cell(w, 7, h, border=1, fill=True, align="C")
        self.ln()
        self.set_text_color(30, 30, 30)

    def table_row(self, widths, cells, fill=False):
        self.set_font("arial", "", 9)
        if fill:
            self.set_fill_color(245, 248, 255)
        for w, c in zip(widths, cells):
            self.cell(w, 6, str(c), border=1, fill=fill, align="C")
        self.ln()


# ── Build PDF ────────────────────────────────────────────────────
pdf = PDF()

# Title page
pdf.title_page()

# 1. Project Overview
pdf.add_page()
pdf.section_title(1, "Proje Tanimi")
pdf.body(
    "Bu sistem, otel misafirlerinin Ingilizce yorum ve sikayetlerini otomatik olarak "
    "analiz ederek 9 farkli sikayet kategorisine siniflandiran bir kural tabanli "
    "yapay zeka motorudur.\n\n"
    "Veri seti olarak Kaggle uzerindeki Datafiniti Hotel Reviews veri seti kullanilmistir "
    "(10.000 otel yorumu).\n"
    "Kaynak: https://www.kaggle.com/datasets/datafiniti/hotel-reviews/data?select=7282_1.csv"
)
pdf.body(
    "Makine ogrenimi veya API kullanmaz. Tamamen bilgi tabani ve IF-THEN kurallari ile "
    "calisir. Bu sayede:"
)
pdf.bullet("Her karar izlenebilir ve aciklanabilir")
pdf.bullet("Yeni kurallar eklemek icin sadece JSON dosyasi guncellenir")
pdf.bullet("GPU veya bulut servisi gerektirmez")
pdf.bullet("Milisaniyeler icinde sonuc verir")

pdf.ln(4)
pdf.sub_title("Proje Adimlari")
steps = [
    ("Veri Kesfi", "10.000 otel yorumu incelendi, sutunlar ve dagilimlar analiz edildi"),
    ("On Isleme", "Metin temizligi, etiketleme, sikayet/sikayet-disi ayirimi"),
    ("Bilgi Tabani Tasarimi", "9 kategori, 180 nesne terimi, 368 sorun terimi, 16 kural"),
    ("Cikarim Motoru", "Kurallari uygulayan siniflandirici fonksiyon"),
    ("Hata Analizi", "Kural iyilestirme, kapsam %61.8 -> %74.9"),
    ("Degerlendirme & Demo", "Test paketi, gorsellestirme, Streamlit arayuzu"),
]
for i, (title, desc) in enumerate(steps, 1):
    pdf.bold_body(f"Adim {i}: {title}")
    pdf.body(f"   {desc}")

# 2. System Architecture
pdf.add_page()
pdf.section_title(2, "Sistem Mimarisi")
pdf.body("Siniflandirma motoru 6 ardisik adimdan olusur:")
pdf.ln(2)

pdf.sub_title("Adim 1: On Isleme")
pdf.body(
    "Gelen metin kucuk harfe cevrilir, noktalama isaretleri kaldirilir ve "
    "fazla bosluklar temizlenir. Ornek:"
)
pdf.code_block('Girdi: "The Bathroom was FILTHY!!!"\nCikti: "the bathroom was filthy"')

pdf.sub_title("Adim 2: Kavram Tarama")
pdf.body(
    "Temizlenmis metinde iki tur terim aranir:\n"
    "- Nesne terimleri: misafirin bahsettigi yer, esya veya hizmet (bathroom, staff, wifi)\n"
    "- Sorun terimleri: olumsuz durum veya problem ifadesi (dirty, rude, broken)\n\n"
    "Her terim ait oldugu kavram kumesine kaydedilir. Ornegin:\n"
    "  bathroom -> BATHROOM_OBJECTS\n"
    "  dirty -> NEGATIVE_CLEANLINESS"
)

pdf.sub_title("Adim 3: Olumsuzluk Kontrolu")
pdf.body(
    "Sistem bir olumsuzluk sozcugu (not, never, dont vb.) buldugunda, o sozcukten "
    "sonraki 3 kelimeyi \"tehlikeli bolge\" olarak isaretler. Bu bolgeye dusen sorun "
    "terimleri iptal edilir."
)
pdf.bold_body("Ornek 1 - Iptal edilir:")
pdf.code_block(
    '"The room was not dirty"\n'
    '  0     1    2    3    4\n\n'
    '"not" -> pozisyon 3\n'
    'Tehlikeli bolge: pozisyon 4, 5, 6\n'
    '"dirty" -> pozisyon 4 -> bolgenin ICINDE -> IPTAL'
)
pdf.bold_body("Ornek 2 - Iptal edilmez:")
pdf.code_block(
    '"I was not happy but the room was dirty"\n'
    ' 0  1    2    3     4    5    6    7    8\n\n'
    '"not" -> pozisyon 2\n'
    'Tehlikeli bolge: pozisyon 3, 4, 5\n'
    '"dirty" -> pozisyon 8 -> bolgenin DISINDA -> GECERLI'
)
pdf.body(
    "Neden 3 kelime? Ingilizce'de tipik olumsuzlama kaliplari genelde 1-3 kelime icinde "
    'tamamlanir: "not dirty" (1), "not very clean" (2), "not at all dirty" (3).'
)

pdf.add_page()
pdf.sub_title("Adim 4: Kural Degerlendirme (IF-THEN)")
pdf.body("Bulunan nesne ve sorun terimleri, bilgi tabanindaki kurallara karsi degerlendirilir.")
pdf.code_block(
    "IF  nesne in {ROOM_OBJECTS, BATHROOM_OBJECTS}\n"
    "AND sorun in {NEGATIVE_CLEANLINESS}\n"
    "THEN kategori = Temizlik / Kat Hizmetleri"
)
pdf.body(
    "Bir kuralin calismasi icin:\n"
    "1. Metinde, kuralin nesne kumelerinden en az birinde tanimlanan bir terim bulunmali\n"
    "2. Metinde, kuralin sorun kumelerinden en az birinde tanimlanan bir terim bulunmali\n"
    "3. Bu terimlerin ikisi de olumsuzluk tarafindan iptal edilmemis olmali\n\n"
    "Her iki kosul saglandiginda kural calisiyor ve ilgili kategori aktif oluyor. "
    "Birden fazla kural ayni anda calisabilir -> coklu etiketli siniflandirma."
)

pdf.sub_title("Adim 5: Guven Puani Hesaplama")
pdf.body(
    "Bu formul bu proje icin ozel olarak tasarlanmistir. Standart bir kutuphane "
    "formulu degildir. Mantigi: ne kadar cok terim eslesirse ve sikayet ne kadar "
    "sert bir dilde yazilmissa, guven o kadar yuksek olur."
)
pdf.bold_body("Formul:")
pdf.code_block(
    "Ham Puan = (Eslesen nesne sayisi + Eslesen sorun sayisi) x Kural onceligi\n"
    "         + Siddet belirteci sayisi x 2\n\n"
    "Guven Puani = min(Ham Puan / 30, 1.0)"
)
pdf.body(
    "Kural onceligi (priority): Her kural 1-10 arasi bir oncelik degerine sahiptir. "
    "Belirgin kurallar (orn. oda + kirlilik) 10 oncelik alir.\n\n"
    "Siddet belirtecleri: \"worst ever\", \"never again\", \"nightmare\" gibi ifadeler "
    "metinde bulunursa ham puana +2 eklenir (her biri icin).\n\n"
    "Normalizasyon tavani (30) deneysel olarak belirlenmistir."
)
pdf.bold_body("Guven Seviyeleri:")
pdf.body("  HIGH (Yuksek): Puan >= 0.60\n  MEDIUM (Orta): Puan 0.30 - 0.59\n  LOW (Dusuk): Puan < 0.30")

pdf.bold_body("Karsilastirmali Ornek:")
pdf.code_block(
    'Hafif: "The room was dirty"\n'
    "  Nesne: room (1), Sorun: dirty (1), Belirtec: 0\n"
    "  Ham Puan: (1+1) x 10 + 0 = 20\n"
    "  Guven: 20/30 = %66.7 -> HIGH\n\n"
    'Agir: "The room was filthy and disgusting. Stains on the sheets,\n'
    '       mold in the shower. Absolute nightmare."\n'
    "  Nesne: room, sheets, shower (3), Sorun: filthy, disgusting, stains, mold (4)\n"
    "  Belirtec: nightmare (1)\n"
    "  Ham Puan: (3+4) x 10 + 1x2 = 72\n"
    "  Guven: min(72/30, 1.0) = %100 -> HIGH"
)

pdf.sub_title("Adim 6: Sonuc Ciktisi")
pdf.body(
    "En yuksek guven puanina sahip kategori ana kategori olarak secilir. Tum calisan "
    "kurallar, eslesen terimler ve aciklamalar sonuca dahil edilir. Her karar tamamen "
    "izlenebilir ve aciklanabilir olur."
)

# 3. Knowledge Base
pdf.add_page()
pdf.section_title(3, "Bilgi Tabani (Knowledge Base)")

pdf.sub_title("3.1 Sikayet Kategorileri")
widths_cat = [60, 130]
pdf.table_header(widths_cat, ["Kategori", "Aciklama"])
for cid, cat in kb["categories"].items():
    pdf.table_row(widths_cat, [CATEGORY_TR[cid], cat["description"][:70]], fill=(list(kb["categories"].keys()).index(cid) % 2 == 0))

pdf.ln(6)
pdf.sub_title("3.2 Kavram Kumeleri (Concept Sets)")
pdf.bold_body("Nesne Kavram Kumeleri:")
for name, terms in kb["concepts"]["objects"].items():
    pdf.body(f"  {name} ({len(terms)} terim)")

pdf.bold_body("Sorun Kavram Kumeleri:")
for name, terms in kb["concepts"]["issues"].items():
    pdf.body(f"  {name} ({len(terms)} terim)")

pdf.ln(2)
pdf.bold_body("Istatistikler:")
obj_n = sum(len(v) for v in kb["concepts"]["objects"].values())
iss_n = sum(len(v) for v in kb["concepts"]["issues"].values())
pdf.body(
    f"  Toplam nesne terimi: {obj_n}\n"
    f"  Toplam sorun terimi: {iss_n}\n"
    f"  Siddet belirteci: {len(kb['concepts']['amplifiers'])}\n"
    f"  Olumsuzluk sozcugu: {len(kb['concepts']['negation_cues'])}\n"
    f"  Olumsuzluk penceresi: {kb['concepts']['negation_window']} kelime"
)

pdf.ln(4)
pdf.sub_title("3.3 Kural Tablosu")
widths_rule = [12, 38, 60, 60, 12]
pdf.table_header(widths_rule, ["ID", "Kategori", "Nesne Kumeleri", "Sorun Kumeleri", "Onc."])
for i, r in enumerate(kb["rules"]):
    obj_str = ", ".join(r["objects"])[:30]
    iss_str = ", ".join(r["issues"])[:30]
    pdf.table_row(widths_rule, [r["id"], CATEGORY_TR[r["category"]][:20], obj_str, iss_str, str(r["priority"])], fill=(i % 2 == 0))

# 4. Dataset
pdf.add_page()
pdf.section_title(4, "Veri Seti")
total = len(v2)
matched = (v2["final_category"] != "other").sum()
other = (v2["final_category"] == "other").sum()
single = (v2["num_categories"] == 1).sum()
multi = (v2["num_categories"] > 1).sum()

pdf.body(
    f"Sistem, Kaggle uzerindeki Datafiniti Hotel Reviews veri setinden turetilmis "
    f"{total} sikayet yorumu uzerinde test edilmistir.\n\n"
    "Kaynak: https://www.kaggle.com/datasets/datafiniti/hotel-reviews/data?select=7282_1.csv"
)
pdf.bold_body("Genel Istatistikler:")
pdf.body(
    f"  Toplam sikayet: {total}\n"
    f"  Siniflandirilan: {matched} (%{matched/total*100:.1f})\n"
    f"  Siniflandirilamayan: {other} (%{other/total*100:.1f})\n"
    f"  Tek etiketli: {single}\n"
    f"  Coklu etiketli: {multi}"
)

pdf.ln(4)
pdf.sub_title("Kategori Bazinda Dagilim")
final_counts = v2["final_category"].value_counts()
widths_dist = [70, 40, 40]
pdf.table_header(widths_dist, ["Kategori", "Sikayet Sayisi", "Oran (%)"])
for i, (cat, cnt) in enumerate(final_counts.items()):
    if cat == "other":
        continue
    pdf.table_row(widths_dist, [CATEGORY_TR.get(cat, cat), str(cnt), f"%{cnt/total*100:.1f}"], fill=(i % 2 == 0))

# 5. Test Results
pdf.add_page()
pdf.section_title(5, "Dogruluk Metrikleri (Test Paketi)")
pdf.body(
    f"Asagidaki metrikler, {len(TEST_SUITE)} elle hazirlanmis test cumlesine "
    "karsi hesaplanmistir."
)

pdf.ln(2)
pdf.sub_title("Metrik Aciklamalari")
pdf.bold_body("Precision (Kesinlik):")
pdf.body("Sistemin sikayet oldugu tespit ettigi sonuclarin kaci gercekten sikayet? Yuksek precision = az yanlis pozitif.")
pdf.bold_body("Recall (Duyarlilik):")
pdf.body("Gercek sikayetlerin kaci sistem tarafindan yakalandi? Yuksek recall = az kacirilan sikayet.")
pdf.bold_body("F1 Skoru:")
pdf.body("Precision ve Recall'un harmonik ortalamasi. Ikisi arasinda denge kurar; tek bir kalite gostergesidir.")
pdf.bold_body("Exact Match:")
pdf.body("Test cumlesinin tum beklenen kategorileri birebir dogru tahmin edildi mi? En kati metrik.")

# Compute metrics
tp_cat = Counter()
fp_cat = Counter()
fn_cat = Counter()

test_results_data = []
for text, expected in TEST_SUITE:
    result = classify_complaint(text, kb)
    predicted = result["matched_categories"]
    test_results_data.append((text, expected, predicted))

for _, expected, predicted in test_results_data:
    exp_set = set(expected)
    pred_set = set(predicted)
    for c in ALL_CATS:
        if c in exp_set and c in pred_set:
            tp_cat[c] += 1
        elif c not in exp_set and c in pred_set:
            fp_cat[c] += 1
        elif c in exp_set and c not in pred_set:
            fn_cat[c] += 1

total_tp = sum(tp_cat.values())
total_fp = sum(fp_cat.values())
total_fn = sum(fn_cat.values())

micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
micro_f1 = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)
            if (micro_prec + micro_rec) > 0 else 0)
exact = sum(1 for _, e, p in test_results_data if set(e) == set(p))

pdf.ln(4)
pdf.sub_title("Genel Sonuclar")
widths_met = [47, 47, 47, 47]
pdf.table_header(widths_met, ["Precision", "Recall", "F1 Skoru", "Exact Match"])
pdf.table_row(widths_met, [
    f"%{micro_prec*100:.1f}",
    f"%{micro_rec*100:.1f}",
    f"%{micro_f1*100:.1f}",
    f"%{exact/len(TEST_SUITE)*100:.0f} ({exact}/{len(TEST_SUITE)})",
])

pdf.ln(6)
pdf.sub_title("Kategori Bazinda Metrikler")
widths_cm = [50, 15, 15, 15, 30, 30, 25]
pdf.table_header(widths_cm, ["Kategori", "TP", "FP", "FN", "Precision", "Recall", "F1"])
for i, c in enumerate(ALL_CATS):
    tp = tp_cat[c]
    fp = fp_cat[c]
    fn = fn_cat[c]
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec and (prec + rec) > 0) else None
    pdf.table_row(widths_cm, [
        CATEGORY_TR[c][:25],
        str(tp), str(fp), str(fn),
        f"%{prec*100:.0f}" if prec is not None else "-",
        f"%{rec*100:.0f}" if rec is not None else "-",
        f"%{f1*100:.0f}" if f1 is not None else "-",
    ], fill=(i % 2 == 0))

pdf.ln(2)
pdf.body(
    "TP = Dogru Pozitif (gercek sikayet, dogru tahmin)\n"
    "FP = Yanlis Pozitif (sikayet degil ama sistem sikayet dedi)\n"
    "FN = Yanlis Negatif (gercek sikayet ama sistem kacirdi)"
)

# 6. Test Suite Details
pdf.add_page()
pdf.sub_title("Test Paketi Detaylari")

widths_test = [8, 82, 50, 50]
pdf.table_header(widths_test, ["#", "Metin", "Beklenen", "Tahmin"])
for i, (text, expected, predicted) in enumerate(test_results_data, 1):
    exp_set = set(expected)
    pred_set = set(predicted)
    if exp_set == pred_set:
        status_mark = "+"
    elif exp_set & pred_set:
        status_mark = "~"
    else:
        status_mark = "-"

    text_short = text[:55] + "..." if len(text) > 55 else text
    exp_str = ", ".join(CATEGORY_TR.get(c, c)[:18] for c in expected) or "(bos)"
    pred_str = ", ".join(CATEGORY_TR.get(c, c)[:18] for c in predicted) or "(bos)"

    pdf.set_font("arial", "", 8)
    row_h = 5
    if pdf.get_y() > 265:
        pdf.add_page()
        pdf.table_header(widths_test, ["#", "Metin", "Beklenen", "Tahmin"])
    fill = (i % 2 == 0)
    if fill:
        pdf.set_fill_color(245, 248, 255)
    pdf.cell(widths_test[0], row_h, f"{status_mark}{i}", border=1, fill=fill, align="C")
    pdf.cell(widths_test[1], row_h, text_short, border=1, fill=fill)
    pdf.cell(widths_test[2], row_h, exp_str, border=1, fill=fill)
    pdf.cell(widths_test[3], row_h, pred_str, border=1, fill=fill)
    pdf.ln()

pdf.ln(2)
pdf.body("+ = Tam esleme  |  ~ = Kismi esleme  |  - = Eslesmedi")

# 7. Strengths & Limitations
pdf.add_page()
pdf.section_title(6, "Guclu Yanlar ve Sinirliliklar")

pdf.sub_title("Guclu Yanlar")
pdf.bullet("Tam aciklanabilirlik: Her karar hangi kural, hangi terim, hangi puan ile alindi gosterilir")
pdf.bullet("Egitim verisi gerekmez: Sistem kurallara dayalidir, etiketli veri seti gerektirmez")
pdf.bullet("Aninda calisir: GPU veya bulut servisi olmadan milisaniyeler icinde sonuc")
pdf.bullet("Kolay guncellenebilir: Yeni terimler veya kurallar JSON dosyasina eklenerek sistem genisletilir")
pdf.bullet("Coklu etiket destegi: Bir yorum birden fazla kategoriye atanabilir")
pdf.bullet("Olumsuzluk algilama: \"not dirty\" gibi ifadeler yanlis pozitif olusturmaz")

pdf.ln(4)
pdf.sub_title("Sinirliliklar")
pdf.bullet("Dolayli sikayet dili: \"I can't say I was fully entertained\" gibi ustu kapali ifadeleri yakalayamaz")
pdf.bullet("Kelime dagarcigi siniri: Bilgi tabaninda tanimlanmamis terimler eslesmez")
pdf.bullet("Anlam analizi yok: Kelimelerin baglamsal anlamini anlayamaz, sadece eslestirme yapar")
pdf.bullet("Manuel bakim: Yeni sikayet kaliplari icin bilgi tabaninin periyodik guncellenmesi gerekir")

pdf.ln(4)
pdf.sub_title("Kural Tabanli vs Makine Ogrenimi Karsilastirmasi")
widths_comp = [60, 65, 65]
pdf.table_header(widths_comp, ["Ozellik", "Kural Tabanli (Bu Proje)", "Makine Ogrenimi / LLM"])
comparisons = [
    ("Aciklanabilirlik", "Tam", "Kara kutu"),
    ("Egitim verisi", "Gerekmez", "Buyuk veri gerekir"),
    ("GPU / API", "Gerekmez", "Gerekir"),
    ("Guncelleme", "JSON duzenle", "Yeniden egit"),
    ("Kapsam", "~%75", "~%90-95"),
    ("Yeni kaliplar", "Manuel ekleme", "Otomatik ogrenir"),
    ("Maliyet", "Sifir", "API/GPU maliyeti"),
    ("Hiz", "Milisaniye", "Saniye"),
]
for i, (feat, rule, ml) in enumerate(comparisons):
    pdf.table_row(widths_comp, [feat, rule, ml], fill=(i % 2 == 0))

# 8. Hotel Sector Benefits
pdf.add_page()
pdf.section_title(7, "Otel Sektorune Faydasi")
pdf.body(
    "Aqua Fantasy gibi buyuk bir tesis icin bu sistem:"
)
pdf.bullet("Booking.com / TripAdvisor yorumlarini otomatik kategorize edebilir")
pdf.bullet("Hangi departmanda sorun var aninda gorunur (Temizlik mi? Personel mi? Teknik mi?)")
pdf.bullet("Trend analizi: aylik bazda hangi sikayet kategorisi artiyor?")
pdf.bullet("Hizli mudahale: yonetim dogru departmani aninda bilgilendirir")
pdf.bullet("Misafir memnuniyeti olcumu icin somut veri saglar")
pdf.ln(4)
pdf.body(
    "Ornegin: Bir haftada 50 yorum geldi, 30'u \"Temizlik\" kategorisinde -> "
    "Kat hizmetleri mudurune otomatik uyari gonderilebilir."
)

# Save
output_path = "proje_dokumantasyonu.pdf"
pdf.output(output_path)
print(f"PDF olusturuldu: {output_path}")
