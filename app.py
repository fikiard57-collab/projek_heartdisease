"""
Heart Disease (Cleveland) - Aplikasi Klasifikasi Biner dengan Streamlit
Mata Kuliah : Machine Learning | Kelompok : Regu Tulip
Alur: Dataset -> Data Quality -> EDA -> Preprocessing & Modeling -> Evaluasi -> Prediksi
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Prediksi Penyakit Jantung | Regu Tulip",
                   page_icon="❤️", layout="wide")

# ----------------------------------------------------------------------------
# Konstanta
# ----------------------------------------------------------------------------
NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
TARGET = "target"
LABEL = {0: "Tidak Sakit", 1: "Sakit Jantung"}

DESKRIPSI = pd.DataFrame({
    "Fitur": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
              "exang", "oldpeak", "slope", "ca", "thal", "target"],
    "Tipe": ["Numerik", "Kategorikal", "Kategorikal", "Numerik", "Numerik", "Biner",
             "Kategorikal", "Numerik", "Biner", "Numerik", "Kategorikal",
             "Numerik/Diskrit", "Kategorikal", "Biner (target)"],
    "Keterangan": [
        "Usia pasien (tahun)", "Jenis kelamin (0 = perempuan, 1 = laki-laki)",
        "Jenis nyeri dada (0-3)", "Tekanan darah istirahat (mmHg)",
        "Kolesterol serum (mg/dL)", "Gula darah puasa > 120 mg/dL (1 = ya)",
        "Hasil EKG istirahat (0-2)", "Denyut jantung maksimum (bpm)",
        "Angina akibat olahraga (1 = ya)", "Depresi ST akibat olahraga",
        "Kemiringan segmen ST (0-2)", "Jumlah pembuluh utama terlihat fluoroskopi (0-3)",
        "Hasil thalium (1-3)", "0 = tidak ada penyakit, 1 = ada penyakit"],
})

MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=6,
                                                    random_state=42),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=7),
}


# ----------------------------------------------------------------------------
# Data & model
# ----------------------------------------------------------------------------
@st.cache_data
def load_raw() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).parent / "data" / "heart.csv")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Kode 'hilang' pada versi CSV ini: ca = 4 dan thal = 0 -> NaN."""
    d = df.copy()
    d.loc[d["ca"] == 4, "ca"] = np.nan
    d.loc[d["thal"] == 0, "thal"] = np.nan
    return d


def build_pipeline(model) -> Pipeline:
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])
    return Pipeline([("pre", pre), ("clf", model)])


@st.cache_resource
def train_all(test_size: float, seed: int):
    df = clean(load_raw())
    X, y = df[NUM_COLS + CAT_COLS], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                          stratify=y, random_state=seed)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    out = {}
    for name, make in MODELS.items():
        pipe = build_pipeline(make()).fit(Xtr, ytr)
        pred, proba = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
        out[name] = {
            "pipe": pipe, "pred": pred, "proba": proba,
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred),
            "Recall": recall_score(yte, pred),
            "F1-Score": f1_score(yte, pred),
            "ROC-AUC": roc_auc_score(yte, proba),
            "CV Acc (5-fold)": cross_val_score(build_pipeline(make()), X, y,
                                               cv=skf, scoring="accuracy").mean(),
        }
    return out, Xtr, Xte, ytr, yte


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("❤️ Heart Disease")
st.sidebar.caption("Cleveland • Klasifikasi Biner")
page = st.sidebar.radio("Menu", ["🏠 Beranda", "📋 Dataset & Data Quality",
                                 "📊 EDA", "⚙️ Modeling", "📈 Evaluasi Model",
                                 "🩺 Prediksi"])
st.sidebar.divider()
st.sidebar.subheader("Pengaturan Model")
test_size = st.sidebar.slider("Ukuran data uji", 0.1, 0.4, 0.2, 0.05)
seed = st.sidebar.number_input("Random state", 0, 999, 42)
st.sidebar.divider()
st.sidebar.caption("Regu Tulip: Krisna Irawan Saputra, Fiki Ardiansyah, "
                   "Gunawan Arya Widiantoro")

raw = load_raw()
df = clean(raw)

# ----------------------------------------------------------------------------
# 1. Beranda
# ----------------------------------------------------------------------------
if page == "🏠 Beranda":
    st.title("❤️ Prediksi Penyakit Jantung (Heart Disease Cleveland)")
    st.markdown(
        "Aplikasi ini memuat alur *machine learning* end-to-end: **EDA → "
        "preprocessing → modeling → evaluasi → prediksi** pada dataset Heart "
        "Disease Cleveland (UCI Machine Learning Repository) untuk menentukan "
        "apakah pasien memiliki penyakit jantung.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah data", f"{len(df)}")
    c2.metric("Jumlah fitur", f"{df.shape[1] - 1}")
    c3.metric("Pasien sakit (1)", int((df[TARGET] == 1).sum()))
    c4.metric("Pasien sehat (0)", int((df[TARGET] == 0).sum()))
    st.subheader("Cara memakai")
    st.markdown(
        "1. **Dataset & Data Quality**: lihat data, missing value, duplikat, outlier.\n"
        "2. **EDA**: distribusi, korelasi, dan perbandingan fitur terhadap target.\n"
        "3. **Modeling**: lihat pipeline preprocessing dan algoritma yang dipakai.\n"
        "4. **Evaluasi Model**: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix.\n"
        "5. **Prediksi**: isi data pasien dan dapatkan prediksi.")
    st.warning("Aplikasi ini untuk keperluan pembelajaran, bukan alat diagnosis medis.")

# ----------------------------------------------------------------------------
# 2. Dataset & Data Quality
# ----------------------------------------------------------------------------
elif page == "📋 Dataset & Data Quality":
    st.title("📋 Dataset & Data Quality")
    t1, t2, t3, t4 = st.tabs(["Data", "Data Dictionary", "Missing & Duplikat", "Outlier"])

    with t1:
        n = st.slider("Jumlah baris ditampilkan", 5, len(df), 10)
        st.dataframe(df.head(n))
        st.caption(f"Ukuran data: {df.shape[0]} baris × {df.shape[1]} kolom")
        st.subheader("Statistik deskriptif")
        st.dataframe(df[NUM_COLS + ["ca"]].describe().T.round(2))
        st.download_button("⬇️ Unduh data (CSV)", df.to_csv(index=False),
                           "heart_cleveland.csv", "text/csv")

    with t2:
        st.dataframe(DESKRIPSI, hide_index=True)

    with t3:
        miss = df.isna().sum()
        mt = pd.DataFrame({"Missing": miss, "Persen (%)": (miss / len(df) * 100).round(2)})
        c1, c2 = st.columns(2)
        c1.markdown("**Missing value** (kode `ca = 4` dan `thal = 0` dianggap hilang)")
        c1.dataframe(mt[mt["Missing"] > 0])
        c1.caption("Penanganan: imputasi modus (most frequent) di dalam pipeline.")
        c2.markdown("**Data duplikat**")
        c2.metric("Baris duplikat", int(df.duplicated().sum()))
        c2.caption("Dicek dengan `duplicated()` sebelum pemodelan.")
        if c2.checkbox("Tampilkan baris duplikat"):
            c2.dataframe(df[df.duplicated(keep=False)])

    with t4:
        rows = []
        for c in NUM_COLS:
            q1, q3 = df[c].quantile([.25, .75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            rows.append({"Fitur": c, "Batas bawah": round(lo, 2), "Batas atas": round(hi, 2),
                         "Jumlah outlier": int(((df[c] < lo) | (df[c] > hi)).sum())})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Metode IQR (1,5×IQR). Outlier tidak dihapus karena nilai ekstrem "
                   "masih dapat bermakna secara klinis.")
        f = st.selectbox("Boxplot fitur", NUM_COLS)
        st.plotly_chart(px.box(df, x=TARGET, y=f, color=TARGET, points="outliers",
                               labels={TARGET: "Target"}))

# ----------------------------------------------------------------------------
# 3. EDA
# ----------------------------------------------------------------------------
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    t1, t2, t3, t4 = st.tabs(["Target", "Numerik", "Kategorikal", "Korelasi"])
    d = df.copy()
    d["Kelas"] = d[TARGET].map(LABEL)

    with t1:
        vc = d["Kelas"].value_counts().reset_index()
        vc.columns = ["Kelas", "Jumlah"]
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(vc, x="Kelas", y="Jumlah", color="Kelas", text="Jumlah"))
        c2.plotly_chart(px.pie(vc, names="Kelas", values="Jumlah", hole=.4))
        rasio = d[TARGET].mean() * 100
        st.info(f"Proporsi kelas 1 = {rasio:.1f}%. Kelas relatif seimbang, sehingga "
                "accuracy masih layak dipakai, namun recall tetap penting pada kasus medis.")

    with t2:
        f = st.selectbox("Pilih fitur numerik", NUM_COLS)
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(d, x=f, color="Kelas", barmode="overlay",
                                     opacity=.65, marginal="box"))
        c2.plotly_chart(px.violin(d, x="Kelas", y=f, color="Kelas", box=True))
        st.plotly_chart(px.scatter(d, x="age", y="thalach", color="Kelas",
                                   size="oldpeak", hover_data=["chol", "trestbps"],
                                   title="Usia vs Denyut jantung maksimum"))

    with t3:
        f = st.selectbox("Pilih fitur kategorikal", CAT_COLS)
        ct = d.groupby([f, "Kelas"]).size().reset_index(name="Jumlah")
        st.plotly_chart(px.bar(ct, x=f, y="Jumlah", color="Kelas", barmode="group",
                               text="Jumlah"))
        rate = d.groupby(f)[TARGET].mean().mul(100).round(1).reset_index()
        rate.columns = [f, "% Sakit Jantung"]
        st.dataframe(rate, hide_index=True)

    with t4:
        corr = df.corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr.round(2), text_auto=True, aspect="auto",
                                  color_continuous_scale="RdBu_r", zmin=-1, zmax=1))
        ct = corr[TARGET].drop(TARGET).sort_values()
        st.plotly_chart(px.bar(ct, orientation="h", title="Korelasi fitur terhadap target",
                               labels={"value": "Korelasi", "index": "Fitur"}))

# ----------------------------------------------------------------------------
# 4. Modeling
# ----------------------------------------------------------------------------
elif page == "⚙️ Modeling":
    st.title("⚙️ Preprocessing & Modeling")
    st.markdown(
        f"""**Pipeline** (satu objek sehingga tidak terjadi *data leakage*):

| Tahap | Fitur | Perlakuan |
|---|---|---|
| Imputasi | numerik | median |
| Scaling | `{', '.join(NUM_COLS)}` | StandardScaler |
| Imputasi | kategorikal/diskrit | modus (most frequent) |
| Encoding | `{', '.join(CAT_COLS)}` | One-Hot Encoding |

Pembagian data: **stratified train/test split** (data uji = {test_size:.0%}, random state = {seed}).
Validasi tambahan: **Stratified 5-Fold Cross Validation**.""")
    res, Xtr, Xte, ytr, yte = train_all(test_size, int(seed))
    c1, c2 = st.columns(2)
    c1.metric("Data latih", len(Xtr))
    c2.metric("Data uji", len(Xte))
    st.subheader("Algoritma")
    st.markdown(
        "- **Logistic Regression** (max_iter=1000)\n"
        "- **Decision Tree** (max_depth=4)\n"
        "- **Random Forest** (300 pohon, max_depth=6)\n"
        "- **K-Nearest Neighbors** (k=7)")
    st.success("Semua model sudah dilatih. Buka menu **Evaluasi Model** untuk hasilnya.")

# ----------------------------------------------------------------------------
# 5. Evaluasi
# ----------------------------------------------------------------------------
elif page == "📈 Evaluasi Model":
    st.title("📈 Evaluasi Model")
    res, Xtr, Xte, ytr, yte = train_all(test_size, int(seed))
    keys = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CV Acc (5-fold)"]
    tbl = pd.DataFrame({m: {k: r[k] for k in keys} for m, r in res.items()}).T
    best = tbl["F1-Score"].idxmax()
    st.subheader("Perbandingan model")
    st.dataframe(tbl.style.format("{:.3f}").highlight_max(axis=0, color="#c6efce"))
    st.caption(f"Model terbaik berdasarkan F1-Score: **{best}**")
    st.plotly_chart(px.bar(tbl.reset_index().melt("index"), x="index", y="value",
                           color="variable", barmode="group",
                           labels={"index": "Model", "value": "Skor", "variable": "Metrik"}))

    st.subheader("Detail per model")
    name = st.selectbox("Pilih model", list(res), index=list(res).index(best))
    r = res[name]
    c1, c2 = st.columns(2)
    cm = confusion_matrix(yte, r["pred"])
    c1.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              x=["Pred 0", "Pred 1"], y=["Aktual 0", "Aktual 1"],
                              title="Confusion Matrix"))
    fpr, tpr, _ = roc_curve(yte, r["proba"])
    fig = go.Figure()
    fig.add_scatter(x=fpr, y=tpr, name=f"AUC = {r['ROC-AUC']:.3f}")
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"), name="Acak")
    fig.update_layout(title="Kurva ROC", xaxis_title="FPR", yaxis_title="TPR")
    c2.plotly_chart(fig)
    tn, fp, fn, tp = cm.ravel()
    st.markdown(f"TN = **{tn}**, FP = **{fp}**, FN = **{fn}**, TP = **{tp}**. "
                f"FN adalah pasien sakit yang terlewat; pada kasus medis nilai ini "
                f"sebaiknya sekecil mungkin (recall tinggi).")

    clf, pre = r["pipe"].named_steps["clf"], r["pipe"].named_steps["pre"]
    names = pre.get_feature_names_out()
    imp = None
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        imp = np.abs(clf.coef_[0])
    if imp is not None:
        fi = pd.Series(imp, index=[n.split("__")[1] for n in names]).sort_values().tail(12)
        st.plotly_chart(px.bar(fi, orientation="h", title="Fitur paling berpengaruh",
                               labels={"value": "Penting", "index": "Fitur"}))

# ----------------------------------------------------------------------------
# 6. Prediksi
# ----------------------------------------------------------------------------
else:
    st.title("🩺 Prediksi Pasien Baru")
    res, *_ = train_all(test_size, int(seed))
    name = st.selectbox("Model", list(res), index=2)
    with st.form("form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Usia (tahun)", 20, 90, 54)
        sex = c1.selectbox("Jenis kelamin", [1, 0], format_func=lambda x: "Laki-laki" if x else "Perempuan")
        cp = c1.selectbox("Jenis nyeri dada (cp)", [0, 1, 2, 3])
        trestbps = c1.number_input("Tekanan darah istirahat", 80, 220, 130)
        chol = c2.number_input("Kolesterol (mg/dL)", 100, 600, 245)
        fbs = c2.selectbox("Gula darah puasa > 120", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        restecg = c2.selectbox("EKG istirahat (restecg)", [0, 1, 2])
        thalach = c2.number_input("Denyut jantung maks", 60, 220, 150)
        exang = c3.selectbox("Angina saat olahraga", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        oldpeak = c3.number_input("Oldpeak", 0.0, 7.0, 1.0, 0.1)
        slope = c3.selectbox("Slope", [0, 1, 2])
        ca = c3.selectbox("Jumlah pembuluh (ca)", [0, 1, 2, 3])
        thal = c3.selectbox("Thal", [1, 2, 3])
        go_ = st.form_submit_button("Prediksi", type="primary")
    if go_:
        x = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol,
                               fbs=fbs, restecg=restecg, thalach=thalach, exang=exang,
                               oldpeak=oldpeak, slope=slope, ca=ca, thal=thal)])
        p = float(res[name]["pipe"].predict_proba(x[NUM_COLS + CAT_COLS])[0, 1])
        if p >= .5:
            st.error(f"Prediksi: **{LABEL[1]}** (probabilitas {p:.1%})")
        else:
            st.success(f"Prediksi: **{LABEL[0]}** (probabilitas sakit {p:.1%})")
        g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100,
                                   number={"suffix": "%"},
                                   title={"text": "Risiko penyakit jantung"},
                                   gauge={"axis": {"range": [0, 100]},
                                          "steps": [{"range": [0, 40], "color": "#c6efce"},
                                                    {"range": [40, 60], "color": "#ffeb9c"},
                                                    {"range": [60, 100], "color": "#ffc7ce"}]}))
        st.plotly_chart(g)
        st.caption("Hasil bersifat edukatif dan bukan pengganti diagnosis dokter.")
