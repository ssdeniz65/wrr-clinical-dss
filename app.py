# app.py — WRR ≥0.5 Klinik Karar Destek Sistemi (Streamlit)
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import io

THRESHOLD = 0.13
ID_COL   = "SIRA NO:"
NAME_COL = "ADI SOYADI"

FEATURES = [
    "YAŞ",
    "VKİ",
    "BEK. DEPRESYON ÖLÇEĞİ",
    "(YEME SİTİLİ) YEMEK YEME SİTİLİ P.",
    "HGB A1C",
    "HOMO İNDEKSİ",
    "pctWL_0_3",
]

REQUIRED_COLS = FEATURES + ["BAŞLANGIÇ KİLOSU", "0.AY", "3.AY", "TEDAVI"]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def load_coefficients(csv_file):
    t2 = pd.read_csv(csv_file)
    coef = dict(zip(t2["Predictor"], t2["Beta"]))
    if "const" not in coef:
        raise ValueError("Katsayı dosyasında 'const' satırı yok.")
    return coef

def compute_pctwl(df):
    w0 = df["0.AY"].fillna(df["BAŞLANGIÇ KİLOSU"])
    return (w0 - df["3.AY"]) / w0 * 100

def predict_prob(row, coef):
    z = coef["const"]
    for f in FEATURES:
        val = row.get(f, 0)
        if pd.isna(val):
            val = 0
        z += coef[f] * val
    return sigmoid(z)

def risk_label(p):
    return "🔴 Yüksek Risk" if p >= THRESHOLD else "🟢 Düşük Risk"

def recommendation(p):
    if p >= THRESHOLD:
        return (
            "• Aylık yakın takip\n"
            "• Davranışsal ve beslenme müdahalelerini artır\n"
            "• Psikolojik destek / metabolik değerlendirme düşün"
        )
    return (
        "• Standart takip (2–3 ayda bir)\n"
        "• Mevcut yaşam tarzı programına devam"
    )

def generate_pdf(patient, prob):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27,11.69))
        plt.axis("off")

        fig.text(0.08,0.93,"Kilo Geri Alım Riski – Klinik Rapor",fontsize=16,weight="bold")
        fig.text(0.08,0.89,f"Tarih: {datetime.now().strftime('%d.%m.%Y')}",fontsize=10)

        fig.text(0.08,0.84,f"Hasta: {patient.get(NAME_COL,'NA')}",fontsize=12)
        fig.text(0.08,0.81,f"Sıra No: {patient.get(ID_COL,'NA')}",fontsize=12)

        fig.text(0.08,0.75,f"Tahmini Risk: %{prob*100:.1f}",fontsize=14,weight="bold")
        fig.text(0.08,0.72,f"Sınıf (t=0.13): {risk_label(prob)}",fontsize=13)

        fig.text(0.08,0.66,"Klinik Öneri:",fontsize=12,weight="bold")
        fig.text(0.10,0.63,recommendation(prob),fontsize=11)

        fig.text(0.08,0.56,"Model girdileri:",fontsize=12,weight="bold")
        y = 0.53
        for f in FEATURES:
            fig.text(0.10,y,f"- {f}: {patient.get(f)}",fontsize=11)
            y -= 0.03

        fig.text(0.08,0.05,"Not: Bu çıktı klinik karar desteği amaçlıdır.",fontsize=9)

        pdf.savefig(fig)
        plt.close(fig)

    buf.seek(0)
    return buf

st.set_page_config(page_title="WRR Klinik DSS", layout="centered")
st.title("🩺 WRR ≥0.5 – Klinik Karar Destek Sistemi")

coef_file = st.file_uploader("📄 Model katsayı dosyası (Table2 CSV)", type="csv")
excel_file = st.file_uploader("📂 Hasta Excel dosyası", type="xlsx")

if coef_file and excel_file:
    coef = load_coefficients(coef_file)
    df = pd.read_excel(excel_file)
    df.columns = df.columns.str.strip()

    df = df[df["TEDAVI"] == 0].copy()
    df["pctWL_0_3"] = compute_pctwl(df)

    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if NAME_COL not in df.columns:
        df[NAME_COL] = "NA"
    if ID_COL not in df.columns:
        df[ID_COL] = df.index.astype(str)

    idx = st.selectbox(
        "👤 Hasta seç",
        df.index,
        format_func=lambda i: f"{df.loc[i, NAME_COL]} (Sıra No: {df.loc[i, ID_COL]})"
    )

    patient = df.loc[idx]
    prob = predict_prob(patient, coef)

    st.metric("WRR ≥0.5 Riski", f"%{prob*100:.1f}")
    st.markdown(f"### {risk_label(prob)}")

    pdf = generate_pdf(patient, prob)
    st.download_button("⬇ Klinik PDF indir", pdf, f"KlinikRapor_{patient.get(ID_COL)}.pdf", "application/pdf")
