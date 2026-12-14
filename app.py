"""
Heart Disease (Cleveland) - Dashboard Klasifikasi Biner dengan Streamlit
Mata Kuliah : Machine Learning | Kelompok : Regu Tulip
Terintegrasi dengan Materi Praktikum Pertemuan 4 (10 Masalah EDA & PCA) & Pertemuan 5 (6 Model & Evaluasi)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="CardioScope | Regu Tulip", page_icon="❤️", layout="wide")

# ============================================================================
# Tema & CSS
# ============================================================================
RED, TEAL, NAVY, SAND = "#c8102e", "#2a9d8f", "#16213e", "#e6dccf"
CMAP = {"Sehat": TEAL, "Sakit Jantung": RED}
DIV = [[0, "#2a6f97"], [.5, "#f7f1e8"], [1, RED]]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, [class*="css"] {font-family:'IBM Plex Sans',sans-serif;}
h1,h2,h3,h4 {font-family:'Fraunces',serif !important; letter-spacing:-.01em;}
.block-container {padding-top:2rem; max-width:1280px;}
section[data-testid="stSidebar"] {border-right:1px solid #e6dccf;}
.hero {background:linear-gradient(135deg,#16213e 0%,#1f2f57 60%,#3a1c2b 100%); color:#f7f1e8;
  border-radius:22px; padding:34px 38px 20px; margin-bottom:22px; position:relative; overflow:hidden;}
.hero h1 {color:#fff; font-size:2.6rem; margin:0 0 6px; font-weight:800;}
.hero p {color:#d9d2c6; max-width:760px; font-size:1.02rem; margin:0 0 6px;}
.hero .tag {display:inline-block; background:rgba(200,16,46,.9); color:#fff; font-size:.72rem;
  letter-spacing:.14em; text-transform:uppercase; padding:4px 12px; border-radius:99px; margin-bottom:14px;}
.ecg {width:100%; height:70px; margin-top:6px;}
.ecg path {stroke:#ff4d6d; stroke-width:2.4; fill:none; stroke-dasharray:1400; stroke-dashoffset:1400;
  animation:draw 4s linear infinite;}
@keyframes draw {to {stroke-dashoffset:0;}}
.kpi {background:#fff; border:1px solid #e6dccf; border-radius:16px; padding:16px 18px;
  border-top:4px solid var(--c,#c8102e); box-shadow:0 2px 10px rgba(22,33,62,.05);}
.kpi .l {font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; color:#7a7467;}
.kpi .v {font-family:'Fraunces',serif; font-size:2.1rem; font-weight:800; color:#16213e; line-height:1.15;}
.kpi .s {font-size:.8rem; color:#7a7467;}
.step {background:#fff; border:1px solid #e6dccf; border-radius:16px; padding:16px; height:100%;}
.step b {font-family:'Fraunces',serif; font-size:1.05rem;}
.step .n {color:#c8102e; font-weight:700; font-size:.8rem; letter-spacing:.1em;}
.result {border-radius:18px; padding:22px 26px; color:#fff; margin-bottom:10px;}
.result h2 {color:#fff; margin:0; font-size:1.9rem;}
.stTabs [data-baseweb="tab-list"] {gap:6px; flex-wrap:wrap;}
.stTabs [data-baseweb="tab"] {background:#f2e9df; border-radius:10px 10px 0 0; padding:8px 16px;}
.stTabs [aria-selected="true"] {background:#fff; border-bottom:3px solid #c8102e;}
div[data-testid="stDataFrame"] {border:1px solid #e6dccf; border-radius:12px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


def sty(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=55, b=10),
                      font=dict(family="IBM Plex Sans", color="#1d2330"),
                      title_font=dict(family="Fraunces", size=17),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      colorway=[RED, TEAL, "#e9a23b", "#2a6f97", "#7b2d8e", "#6b705c"],
                      legend=dict(orientation="h", y=-0.18))
    fig.update_xaxes(gridcolor="#eee6da")
    fig.update_yaxes(gridcolor="#eee6da")
    return fig


def show(fig, c=st, h=380):
    c.plotly_chart(sty(fig, h), theme=None)


def kpi(c, label, value, sub="", color=RED):
    c.markdown(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
               f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
               unsafe_allow_html=True)


# ============================================================================
# Konstanta & Materi Referensi
# ============================================================================
NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATS = NUM_COLS + CAT_COLS
TARGET = "target"
LABEL = {0: "Sehat", 1: "Sakit Jantung"}
SEXL = {0: "Perempuan", 1: "Laki-laki"}
YN = {0: "Tidak", 1: "Ya"}

DESKRIPSI = pd.DataFrame({
    "Fitur": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
              "exang", "oldpeak", "slope", "ca", "thal", "target"],
    "Tipe": ["Numerik", "Kategorikal", "Kategorikal", "Numerik", "Numerik", "Biner",
             "Kategorikal", "Numerik", "Biner", "Numerik", "Kategorikal",
             "Kategorikal/Diskrit", "Kategorikal", "Biner (target)"],
    "Keterangan": [
        "Usia pasien (tahun)", "Jenis kelamin (0 = perempuan, 1 = laki-laki)",
        "Jenis nyeri dada (0 = typical angina, 1 = atypical, 2 = non-anginal, 3 = asymptomatic)",
        "Tekanan darah istirahat (mmHg)", "Kolesterol serum (mg/dL)",
        "Gula darah puasa > 120 mg/dL (1 = ya)", "Hasil EKG istirahat (0-2)",
        "Denyut jantung maksimum (bpm)", "Angina akibat olahraga (1 = ya)",
        "Depresi ST akibat olahraga", "Kemiringan segmen ST puncak (0-2)",
        "Jumlah pembuluh darah utama via fluoroskopi (0-3)",
        "Hasil tes thalassemia (1-3)", "0 = sehat (tidak ada penyakit), 1 = sakit jantung"]})

EDA_10_MASALAH = pd.DataFrame([
    {"No": 1, "Masalah Kritis EDA": "Kebocoran Data (Data Leakage)",
     "Sebelum Mitigasi": "Seleksi fitur di seluruh data: AUC noise 0,722; Silhouette uji 0,213",
     "Sesudah Mitigasi": "Isolasi via Pipeline: AUC noise 0,520; Silhouette uji 0,170",
     "Kesimpulan Praktikum": "Evaluasi jujur; semua tahap yang belajar dari data wajib di dalam Pipeline."},
    {"No": 2, "Masalah Kritis EDA": "Penskalaan Salah Sasaran (Skewness)",
     "Sebelum Mitigasi": "Skewness oldpeak tetap 1,27 setelah StandardScaler",
     "Sesudah Mitigasi": "Turun menjadi 0,40 (Log1p) dan 0,12 (Yeo-Johnson)",
     "Kesimpulan Praktikum": "Penskalaan linear tidak mengubah bentuk distribusi; gunakan Yeo-Johnson."},
    {"No": 3, "Masalah Kritis EDA": "Listwise Deletion pada Data MNAR",
     "Sebelum Mitigasi": "dropna membuang 65 baris (21,5%); mean chol turun 246,26 → 236,99",
     "Sesudah Mitigasi": "303 baris terjaga + flag chol_missing; mean 236,57",
     "Kesimpulan Praktikum": "Ukuran sampel terjaga dan sinyal ketidakhadiran tersimpan lewat indikator."},
    {"No": 4, "Masalah Kritis EDA": "Multikolinearitas Antarprediktor",
     "Sebelum Mitigasi": "Duplikat satuan (chol & chol_mmol): VIF ≈ 188,9 (> ambang 5)",
     "Sesudah Mitigasi": "Setelah kolom duplikat dihapus: seluruh VIF turun ke 1,06–1,35",
     "Kesimpulan Praktikum": "Audit kolom duplikat dari sumber/satuan berbeda wajib dilakukan."},
    {"No": 5, "Masalah Kritis EDA": "Paradoks Akurasi (Imbalanced Class)",
     "Sebelum Mitigasi": "Akurasi 91,7% (tebak mayoritas), tapi Recall kelas sakit 0%",
     "Sesudah Mitigasi": "class_weight='balanced': Recall naik ke 0,50, F1-Makro 0,519",
     "Kesimpulan Praktikum": "Pada kasus medis, Recall kelas sakit jauh lebih krusial daripada akurasi."},
    {"No": 6, "Masalah Kritis EDA": "Bias Asumsi Linearitas (Pearson)",
     "Sebelum Mitigasi": "Pearson r=0,085 (p=0,139) menyimpulkan chol tidak signifikan",
     "Sesudah Mitigasi": "Spearman ρ=0,121 (p=0,035) & MI=0,055 (prevalensi naik 39,7% → 54,1%)",
     "Kesimpulan Praktikum": "Gunakan Spearman / Mutual Information agar fitur non-linear tidak terbuang."},
    {"No": 7, "Masalah Kritis EDA": "Fitur ID Berkardinalitas Tinggi",
     "Sebelum Mitigasi": "PatientID menyerap 100% importance; akurasi uji semu 1,00",
     "Sesudah Mitigasi": "Tanpa ID: importance kembali ke age & thalach; akurasi uji 0,637",
     "Kesimpulan Praktikum": "Kolom identitas unik membocorkan urutan baris dan wajib dihapus."},
    {"No": 8, "Masalah Kritis EDA": "Masking Effect Outlier (Z-Score)",
     "Sebelum Mitigasi": "Z-Score klasik hanya menangkap 2 dari 3 anomali (nilai 450 lolos)",
     "Sesudah Mitigasi": "Modified Z-Score (Median/MAD) menangkap seluruh anomali (3 dari 3)",
     "Kesimpulan Praktikum": "Gunakan statistik resisten (Median & MAD) untuk audit multi-anomali."},
    {"No": 9, "Masalah Kritis EDA": "Pengabaian Multimodalitas Fitur",
     "Sebelum Mitigasi": "Prevalensi global tunggal 45,5% menutupi variasi pasien",
     "Sesudah Mitigasi": "K-Means (k=3) mengungkap 3 strata risiko: 22,2%, 37,2%, dan 81,3%",
     "Kesimpulan Praktikum": "Dekomposisi klaster mengungkap subpopulasi tersembunyi untuk triase."},
    {"No": 10, "Masalah Kritis EDA": "Menghapus Outlier Klinis Valid",
     "Sebelum Mitigasi": "Hapus pagar Tukey membuang 5 pasien dengan prevalensi sakit 80%",
     "Sesudah Mitigasi": "Data utuh (303 baris); skewness distabilkan via Yeo-Johnson",
     "Kesimpulan Praktikum": "Nilai ekstrem klinis adalah sinyal penting (True Positive), jangan dihapus."}
])


# ============================================================================
# Data & model
# ============================================================================
@st.cache_data
def load_raw():
    p1 = Path(__file__).parent / "data" / "heart.csv"
    p2 = Path(__file__).parent / "heart.csv"
    return pd.read_csv(p1 if p1.exists() else p2)


def clean(df):
    d = df.copy()
    d.loc[d["ca"] == 4, "ca"] = np.nan
    d.loc[d["thal"] == 0, "thal"] = np.nan
    return d


def make_models(hp):
    c, dt_d, rf_n, rf_d, knn_k, svm_c, gb_lr = hp
    return {
        "Logistic Regression": LogisticRegression(C=c, max_iter=2000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=knn_k),
        "SVM (RBF)": SVC(C=svm_c, kernel="rbf", probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=dt_d, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=rf_n, max_depth=rf_d, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(learning_rate=gb_lr, n_estimators=100,
                                                        max_depth=3, random_state=42),
    }


def build_pipeline(model):
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    return Pipeline([("pre", ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])),
                     ("clf", model)])


@st.cache_resource
def train_all(test_size, seed, hp):
    df = clean(load_raw())
    X, y = df[FEATS], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    scoring = {"acc": "accuracy", "f1": "f1", "auc": "roc_auc"}
    out = {}
    for name, model in make_models(hp).items():
        pipe = build_pipeline(model).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte)[:, 1]
        train_acc = accuracy_score(ytr, pipe.predict(Xtr))
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        cv_res = cross_validate(build_pipeline(make_models(hp)[name]), Xtr, ytr, cv=skf, scoring=scoring)
        out[name] = {
            "pipe": pipe, "pred": pred, "proba": proba,
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred, zero_division=0),
            "Recall": recall_score(yte, pred),
            "F1-Score": f1_score(yte, pred),
            "Specificity": spec,
            "ROC-AUC": roc_auc_score(yte, proba),
            "Train Acc": train_acc,
            "CV F1": cv_res["test_f1"].mean(),
            "CV F1 Std": cv_res["test_f1"].std(),
            "CV Acc": cv_res["test_acc"].mean(),
        }
    return out, Xtr, Xte, ytr, yte


@st.cache_data
def run_pca_analysis():
    df = clean(load_raw())
    num_imp = SimpleImputer(strategy="median").fit_transform(df[NUM_COLS])
    cat_imp = SimpleImputer(strategy="most_frequent").fit_transform(df[CAT_COLS])
    ohe = OneHotEncoder(drop="first", sparse_output=False)
    cat_ohe = ohe.fit_transform(cat_imp)
    feat_names = NUM_COLS + list(ohe.get_feature_names_out(CAT_COLS))
    X_comb = np.hstack([num_imp, cat_ohe])
    X_scaled = StandardScaler().fit_transform(X_comb)
    pca = PCA(random_state=42)
    coords = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    loadings = pd.DataFrame(pca.components_.T, index=feat_names,
                            columns=[f"PC{i+1}" for i in range(len(feat_names))])
    return coords, evr, cum_evr, loadings, df[TARGET].values


# ============================================================================
# Sidebar
# ============================================================================
st.sidebar.markdown("## ❤️ CardioScope")
st.sidebar.caption("Heart Disease Cleveland • Regu Tulip")
PAGES = ["🏠 Beranda", "📋 Dataset & Kualitas Data", "📊 Eksplorasi (EDA)",
         "⚙️ Modeling", "📈 Evaluasi Model", "🩺 Prediksi Pasien", "ℹ️ Tentang"]
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed")
st.sidebar.divider()
with st.sidebar.expander("⚙️ Pengaturan Model", expanded=False):
    test_size = st.slider("Ukuran data uji", 0.1, 0.4, 0.2, 0.05)
    seed = int(st.number_input("Random state", 0, 999, 42))
    lr_c = st.select_slider("LogReg: C", [0.01, 0.1, 0.5, 1.0, 5.0, 10.0], 1.0)
    knn_k = st.slider("KNN: k", 1, 25, 7, 2)
    svm_c = st.select_slider("SVM (RBF): C", [0.1, 0.5, 1.0, 2.0, 5.0], 1.0)
    dt_d = st.slider("Decision Tree: max_depth", 2, 10, 4)
    rf_n = st.select_slider("Random Forest: n_estimators", [50, 100, 200, 300, 500], 300)
    rf_d = st.slider("Random Forest: max_depth", 2, 12, 6)
    gb_lr = st.select_slider("Gradient Boosting: lr", [0.01, 0.05, 0.1, 0.2], 0.1)
HP = (lr_c, dt_d, rf_n, rf_d, knn_k, svm_c, gb_lr)
st.sidebar.caption("Fiki Ardiansyah • Krisna Irawan Saputra • Gunawan Arya Widiantoro")

raw = load_raw()
df = clean(raw)
d = df.copy()
d["Kelas"] = d[TARGET].map(LABEL)

ECG = ('<svg class="ecg" viewBox="0 0 1000 70" preserveAspectRatio="none"><path d="M0 40 L120 40 '
       'L140 40 L155 12 L170 62 L185 40 L330 40 L350 40 L365 8 L380 66 L395 40 L560 40 L580 40 '
       'L595 14 L610 60 L625 40 L780 40 L800 40 L815 10 L830 64 L845 40 L1000 40"/></svg>')

# ============================================================================
# 1. Beranda
# ============================================================================
if page == PAGES[0]:
    st.markdown(f"""<div class="hero"><span class="tag">Machine Learning • Universitas Pamulang</span>
    <h1>CardioScope</h1>
    <p>Dashboard analisis komprehensif & prediksi penyakit jantung berbasis dataset Heart Disease Cleveland (UCI).
    Mencakup audit 10 masalah kritis EDA, reduksi dimensi PCA, segmentasi risiko pasien, komparasi 6 algoritma klasifikasi, hingga simulasi prediksi klinis.</p>
    {ECG}</div>""", unsafe_allow_html=True)

    k = st.columns(5)
    kpi(k[0], "Pasien", len(df), "baris data UCI", NAVY)
    kpi(k[1], "Fitur Klinis", len(FEATS), "5 numerik • 8 kategorikal", "#2a6f97")
    kpi(k[2], "Sakit Jantung", f"{(df[TARGET]==1).mean():.1%}", f"{int((df[TARGET]==1).sum())} pasien", RED)
    kpi(k[3], "Sehat", f"{(df[TARGET]==0).mean():.1%}", f"{int((df[TARGET]==0).sum())} pasien", TEAL)
    kpi(k[4], "Rata-rata usia", f"{df.age.mean():.1f}", "tahun", "#e9a23b")
    st.write("")

    c1, c2, c3 = st.columns([1, 1.3, 1.3])
    vc = d["Kelas"].value_counts().reset_index()
    vc.columns = ["Kelas", "Jumlah"]
    show(px.pie(vc, names="Kelas", values="Jumlah", hole=.62, color="Kelas",
                color_discrete_map=CMAP, title="Komposisi kelas target"), c1, 320)
    show(px.histogram(d, x="age", color="Kelas", nbins=20, barmode="overlay", opacity=.7,
                      color_discrete_map=CMAP, title="Sebaran usia pasien"), c2, 320)
    gx = d.assign(Kelamin=d["sex"].map(SEXL)).groupby(["Kelamin", "Kelas"]).size().reset_index(name="n")
    show(px.bar(gx, x="Kelamin", y="n", color="Kelas", barmode="group", color_discrete_map=CMAP,
                title="Jenis kelamin vs kelas", text="n"), c3, 320)

    st.subheader("Alur Kerja Praktikum & Pemodelan")
    s = st.columns(5)
    for col, (n, t, desc) in zip(s, [
            ("01", "Audit 10 Isu EDA", "Leakage, skewness, MNAR, VIF, MAD"),
            ("02", "EDA & Klaster", "Korelasi Spearman/MI & 3 strata risiko"),
            ("03", "Reduksi PCA", "Analisis 20 fitur OHE & loading PC1–PC2"),
            ("04", "6 Model Pipeline", "LogReg, KNN, SVM, DT, RF, GradBoost"),
            ("05", "Evaluasi & Tuning", "Recall medis, ROC-AUC, GridSearchCV")]):
        col.markdown(f'<div class="step"><span class="n">TAHAP {n}</span><br><b>{t}</b>'
                     f'<br><span style="color:#7a7467;font-size:.88rem">{desc}</span></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.warning("Aplikasi ini disusun untuk tujuan akademik dan pembelajaran Machine Learning, bukan alat diagnosis medis.")

# ============================================================================
# 2. Dataset & Kualitas Data
# ============================================================================
elif page == PAGES[1]:
    st.title("📋 Dataset & Kualitas Data")
    miss = df[FEATS].isna().sum()
    dup = int(df.duplicated().sum())
    nout = 0
    for c in NUM_COLS:
        q1, q3 = df[c].quantile([.25, .75])
        nout += int(((df[c] < q1 - 1.5 * (q3 - q1)) | (df[c] > q3 + 1.5 * (q3 - q1))).sum())
    k = st.columns(4)
    kpi(k[0], "Ukuran data", f"{df.shape[0]}×{df.shape[1]}", "baris × kolom", NAVY)
    kpi(k[1], "Missing value", int(miss.sum()), "kode ca=4 & thal=0", "#e9a23b")
    kpi(k[2], "Duplikat", dup, "baris identik", "#2a6f97")
    kpi(k[3], "Outlier (IQR)", nout, "dipertahankan (klinis)", RED)
    st.write("")

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "🔬 10 Masalah Kritis EDA", "🔎 Explorer", "📖 Data Dictionary",
        "🧹 Missing & Duplikat", "📦 Outlier & Masking", "📐 Statistik & Skewness"
    ])
    with t1:
        st.markdown("### Audit & Mitigasi 10 Masalah Kritis EDA (Pertemuan 4)")
        st.caption("Ringkasan pembuktian eksperimental sebelum vs. sesudah mitigasi pada dataset Heart Disease Cleveland.")
        st.dataframe(EDA_10_MASALAH, hide_index=True, use_container_width=True)
        st.info("**Poin Kunci Praktikum:** (1) Seluruh transformasi/seleksi wajib berada di dalam `Pipeline` untuk mencegah *data leakage*; "
                "(2) Nilai ekstrem klinis (seperti `oldpeak > 4.0` dengan prevalensi sakit 80%) tidak boleh dihapus membabi buta melainkan distabilkan dengan transformasi Yeo-Johnson.")
    with t2:
        f1, f2, f3, f4 = st.columns(4)
        sx = f1.multiselect("Jenis kelamin", [0, 1], [0, 1], format_func=SEXL.get)
        ag = f2.slider("Rentang usia", int(df.age.min()), int(df.age.max()),
                       (int(df.age.min()), int(df.age.max())))
        cp = f3.multiselect("Jenis nyeri dada (cp)", sorted(df.cp.unique()), sorted(df.cp.unique()))
        tg = f4.multiselect("Kelas", [0, 1], [0, 1], format_func=LABEL.get)
        sub = df[df.sex.isin(sx) & df.age.between(*ag) & df.cp.isin(cp) & df[TARGET].isin(tg)]
        st.caption(f"Menampilkan {len(sub)} dari {len(df)} pasien")
        st.dataframe(sub, height=360, column_config={
            "age": st.column_config.ProgressColumn("age", min_value=20, max_value=80, format="%d"),
            "thalach": st.column_config.ProgressColumn("thalach", min_value=60, max_value=210, format="%d")})
        st.download_button("⬇️ Unduh hasil filter (CSV)", sub.to_csv(index=False), "heart_filtered.csv")
    with t3:
        st.dataframe(DESKRIPSI, hide_index=True)
        st.caption("Catatan: Pada file CSV bawaan UCI versi tertentu, label `target` terbalik atau berskala 0–4; pada dashboard ini telah dibinerkan menjadi `0 = Sehat` dan `1 = Sakit Jantung`.")
    with t4:
        c1, c2 = st.columns(2)
        mt = miss.reset_index()
        mt.columns = ["Fitur", "Missing"]
        show(px.bar(mt, x="Fitur", y="Missing", text="Missing", title="Missing value per fitur (setelah konversi ca=4 & thal=0)"), c1, 320)
        c1.caption("Terdapat 6 nilai kosong tersembunyi (`ca=4` sebanyak 4 baris, `thal=0` sebanyak 2 baris) yang diimputasi modus di dalam pipeline.")
        c2.markdown("**Audit Baris Duplikat**")
        c2.dataframe(df[df.duplicated(keep=False)] if dup else pd.DataFrame({"Status": ["Tidak ditemukan baris duplikat dalam dataset"]}), hide_index=True)
    with t5:
        rows = []
        for c in NUM_COLS:
            q1, q3 = df[c].quantile([.25, .75])
            i = q3 - q1
            lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
            med = df[c].median()
            mad = np.median(np.abs(df[c] - med))
            mz = 0.6745 * np.abs(df[c] - med) / mad if mad > 0 else np.zeros(len(df))
            rows.append({
                "Fitur": c, "Batas Bawah IQR": round(lo, 2), "Batas Atas IQR": round(hi, 2),
                "Outlier (IQR)": int(((df[c] < lo) | (df[c] > hi)).sum()),
                "Outlier (Mod Z-Score >3.5)": int((mz > 3.5).sum())
            })
        c1, c2 = st.columns([1.15, 1.35])
        c1.dataframe(pd.DataFrame(rows), hide_index=True)
        c1.caption("Outlier tidak dihapus karena merupakan sinyal klinis valid (misal: 5 pasien outlier oldpeak > 4.0 memiliki prevalensi sakit jantung 80%). Modified Z-Score (Median/MAD) digunakan untuk mencegah masking effect.")
        f = c1.selectbox("Pilih Fitur untuk Boxplot", NUM_COLS)
        show(px.box(d, x="Kelas", y=f, color="Kelas", points="all", color_discrete_map=CMAP,
                    title=f"Sebaran & Outlier {f}"), c2, 400)
    with t6:
        st.markdown("#### Statistik Deskriptif & Efek Transformasi Yeo-Johnson")
        desc_tbl = df[NUM_COLS].describe().T.round(2)
        desc_tbl["Skew Awal"] = df[NUM_COLS].skew().round(3)
        desc_tbl["Skew (Log1p)"] = [round(np.log1p(df[c]).skew(), 3) for c in NUM_COLS]
        desc_tbl["Skew (Yeo-Johnson)"] = [round(pd.Series(stats.yeojohnson(df[c])[0]).skew(), 3) for c in NUM_COLS]
        st.dataframe(desc_tbl)
        st.caption("Terbukti pada fitur menceng kanan seperti `oldpeak`, StandardScaler tidak mengubah skewness (`1.270`), sedangkan transformasi **Yeo-Johnson** menurunkannya mendekati simetris (`0.124`).")

# ============================================================================
# 3. EDA (termasuk Klastering Subpopulasi & Reduksi Dimensi PCA)
# ============================================================================
elif page == PAGES[2]:
    st.title("📊 Eksplorasi Data (EDA), Klaster & PCA")
    t1, t2, t3, t4, t5, t6 = st.tabs([
        "🎯 Target & Demografi", "🔢 Numerik", "🏷️ Kategorikal",
        "🔗 Korelasi (Pearson vs Spearman)", "🧩 Subpopulasi (Klaster)", "🧬 Reduksi Dimensi (PCA)"
    ])
    with t1:
        c1, c2 = st.columns(2)
        d["Kelompok usia"] = pd.cut(d.age, [0, 40, 50, 60, 70, 100],
                                    labels=["<40", "40-49", "50-59", "60-69", "70+"])
        g = d.groupby("Kelompok usia", observed=True)[TARGET].mean().mul(100).reset_index()
        show(px.bar(g, x="Kelompok usia", y=TARGET, text=g[TARGET].round(1),
                    title="% penyakit jantung per kelompok usia"), c1)
        sb = d.assign(Kelamin=d.sex.map(SEXL), Nyeri=("cp " + d.cp.astype(str)))
        show(px.sunburst(sb, path=["Kelamin", "Nyeri", "Kelas"], color="Kelas",
                         color_discrete_map=CMAP, title="Kelamin → nyeri dada → kelas"), c2)
    with t2:
        f = st.selectbox("Fitur numerik", NUM_COLS)
        c1, c2 = st.columns(2)
        show(px.histogram(d, x=f, color="Kelas", barmode="overlay", opacity=.7, marginal="box",
                          color_discrete_map=CMAP, title=f"Distribusi {f}"), c1)
        show(px.violin(d, x="Kelas", y=f, color="Kelas", box=True, points="all",
                       color_discrete_map=CMAP, title=f"Violin {f}"), c2)
        a, b, s = st.columns(3)
        x = a.selectbox("Sumbu X", NUM_COLS, 0)
        y = b.selectbox("Sumbu Y", NUM_COLS, 3)
        z = s.selectbox("Ukuran titik", NUM_COLS, 4)
        show(px.scatter(d, x=x, y=y, color="Kelas", size=z, color_discrete_map=CMAP,
                        hover_data=FEATS, title=f"{x} vs {y}"), st, 440)
    with t3:
        rows = []
        for f in CAT_COLS:
            gg = d.groupby(f)[TARGET].mean().mul(100).reset_index()
            gg.columns = ["kategori", "pct"]
            gg["fitur"] = f
            gg["kategori"] = gg["kategori"].astype(int).astype(str)
            rows.append(gg)
        al = pd.concat(rows)
        fig = px.bar(al, x="kategori", y="pct", facet_col="fitur", facet_col_wrap=4,
                     text=al.pct.round(0), color="pct", color_continuous_scale=DIV,
                     title="% penyakit jantung pada tiap kategori")
        fig.update_xaxes(matches=None, showticklabels=True, title=None)
        fig.update_yaxes(matches=None, title=None)
        fig.update_coloraxes(showscale=False)
        show(fig, st, 640)
    with t4:
        corr_p = df.corr(numeric_only=True)
        corr_s = df.corr(method="spearman", numeric_only=True)
        c1, c2 = st.columns([1.35, 1])
        show(px.imshow(corr_s.round(2), text_auto=True, aspect="auto", color_continuous_scale=DIV,
                       zmin=-1, zmax=1, title="Heatmap Korelasi Spearman (Non-Parametrik)"), c1, 560)
        comp_corr = pd.DataFrame({
            "Pearson (r)": corr_p[TARGET].drop(TARGET),
            "Spearman (ρ)": corr_s[TARGET].drop(TARGET)
        }).sort_values("Spearman (ρ)")
        show(px.bar(comp_corr.reset_index().melt("index"), x="value", y="index", color="variable",
                    barmode="group", orientation="h", title="Pearson vs Spearman terhadap Target",
                    labels={"value": "Koefisien Korelasi", "index": "", "variable": "Metode"}), c2, 560)
        st.info("**Temuan Bias Pearson (Masalah EDA #6):** Pada fitur `chol`, korelasi linear Pearson tampak lemah ($r = 0.085, p = 0.139$), "
                "namun korelasi peringkat **Spearman** signifikan ($\\rho = 0.121, p = 0.035$) karena prevalensi penyakit meningkat bertahap mengikuti kuintil kolesterol.")
    with t5:
        st.markdown("### Segmentasi Subpopulasi Pasien dengan K-Means ($k=3$)")
        st.caption("Dekomposisi klaster pada fitur `age`, `thalach`, dan `oldpeak` (tanpa melibatkan label target saat pelatihan) untuk mengatasi bias rata-rata global.")
        Xs = StandardScaler().fit_transform(df[["age", "thalach", "oldpeak"]])
        km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xs)
        df_cl = df.copy()
        df_cl["Klaster"] = "Klaster " + pd.Series(km.labels_).astype(str)
        summary_cl = df_cl.groupby("Klaster").agg(
            Jumlah_Pasien=("age", "size"),
            Rata2_Usia=("age", "mean"),
            Rata2_Thalach=("thalach", "mean"),
            Rata2_Oldpeak=("oldpeak", "mean"),
            Prevalensi_Sakit=(TARGET, lambda s: f"{s.mean():.1%}")
        ).reset_index()
        c1, c2 = st.columns([1.1, 1.3])
        c1.dataframe(summary_cl.round(2), hide_index=True)
        c1.markdown("""
        **Interpretasi Strata Risiko:**
        - **Klaster Risiko Rendah:** Pasien lebih muda dengan detak jantung maksimum (`thalach`) tinggi dan depresi ST rendah.
        - **Klaster Risiko Sedang:** Pasien usia lanjut dengan respons detak jantung menengah.
        - **Klaster Risiko Tinggi:** Detak jantung maksimum rendah disertai lonjakan `oldpeak` (depresi ST tinggi), dengan prevalensi penyakit jantung mencapai **>80%**.
        """)
        show(px.scatter_3d(df_cl, x="age", y="thalach", z="oldpeak", color="Klaster",
                           symbol=df_cl[TARGET].map(LABEL), title="Visualisasi 3D Subpopulasi Pasien"), c2, 460)
    with t6:
        st.markdown("### Reduksi Dimensi dengan Principal Component Analysis (PCA)")
        st.caption("Materi Laporan Pertemuan 4: PCA diterapkan pada 20 fitur hasil One-Hot Encoding (`drop_first=True`) dan StandardScaler.")
        coords, evr, cum_evr, loadings, y_pca = run_pca_analysis()
        n_80 = int(np.argmax(cum_evr >= 0.80) + 1)
        n_95 = int(np.argmax(cum_evr >= 0.95) + 1)
        pk = st.columns(4)
        kpi(pk[0], "Varians PC1", f"{evr[0]:.1%}", "respons jantung olahraga", NAVY)
        kpi(pk[1], "Varians PC1 + PC2", f"{cum_evr[1]:.1%}", "proyeksi 2 dimensi", "#2a6f97")
        kpi(pk[2], "Komponen (80% Info)", f"{n_80} PC", f"dari {len(evr)} fitur OHE", TEAL)
        kpi(pk[3], "Komponen (95% Info)", f"{n_95} PC", "reduksi dimensi moderat (~20%)", RED)
        st.write("")

        c1, c2 = st.columns(2)
        scree_df = pd.DataFrame({
            "Komponen": [f"PC{i+1}" for i in range(len(evr))],
            "Idx": np.arange(1, len(evr) + 1),
            "Varians (%)": evr * 100,
            "Kumulatif (%)": cum_evr * 100
        })
        fig_scree = go.Figure()
        fig_scree.add_bar(x=scree_df["Idx"], y=scree_df["Varians (%)"], name="Individual (%)", marker_color=NAVY)
        fig_scree.add_scatter(x=scree_df["Idx"], y=scree_df["Kumulatif (%)"], name="Kumulatif (%)",
                              mode="lines+markers", line=dict(color=RED, width=2.5))
        fig_scree.add_hline(y=80, line_dash="dash", line_color=TEAL, annotation_text="80% Varians")
        fig_scree.add_hline(y=95, line_dash="dot", line_color="#e9a23b", annotation_text="95% Varians")
        fig_scree.update_layout(title="Scree Plot & Varians Kumulatif PCA", xaxis_title="Jumlah Komponen", yaxis_title="Persentase Varians (%)")
        show(fig_scree, c1, 420)

        proj_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Kelas": pd.Series(y_pca).map(LABEL)})
        show(px.scatter(proj_df, x="PC1", y="PC2", color="Kelas", color_discrete_map=CMAP,
                        title=f"Proyeksi PCA 2D (PC1 {evr[0]:.1%} vs PC2 {evr[1]:.1%})", opacity=0.8), c2, 420)

        c3, c4 = st.columns(2)
        top_pc1 = loadings["PC1"].abs().sort_values(ascending=False).head(6).index
        show(px.bar(loadings.loc[top_pc1, "PC1"].sort_values(), orientation="h",
                    title="Top Loading PC1 ('Respons Jantung saat Aktivitas')",
                    labels={"value": "Bobot Loading", "index": "Fitur"}), c3, 340)
        top_pc2 = loadings["PC2"].abs().sort_values(ascending=False).head(6).index
        show(px.bar(loadings.loc[top_pc2, "PC2"].sort_values(), orientation="h",
                    title="Top Loading PC2 ('Faktor Demografi & Thalassemia')",
                    labels={"value": "Bobot Loading", "index": "Fitur"}), c4, 340)

# ============================================================================
# 4. Modeling
# ============================================================================
elif page == PAGES[3]:
    st.title("⚙️ Preprocessing & Modeling (6 Algoritma)")
    res, Xtr, Xte, ytr, yte = train_all(test_size, seed, HP)
    k = st.columns(4)
    kpi(k[0], "Data latih", len(Xtr), f"{1-test_size:.0%} stratified", NAVY)
    kpi(k[1], "Data uji", len(Xte), f"{test_size:.0%} stratified", "#2a6f97")
    kpi(k[2], "Algoritma", len(res), "linear, jarak, kernel, pohon", TEAL)
    kpi(k[3], "Validasi", "5-Fold", "Stratified CV pada latih", RED)
    st.write("")
    c1, c2 = st.columns(2)
    c1.markdown("### Pipeline Anti-Data Leakage")
    c1.markdown(f"""| Tahap | Fitur | Perlakuan |
|---|---|---|
| Imputasi Numerik | `{', '.join(NUM_COLS)}` | Median (`SimpleImputer`) |
| Penskalaan | Numerik | `StandardScaler` (fit di data latih) |
| Imputasi Kategorikal | `{', '.join(CAT_COLS)}` | Modus (`most_frequent`) |
| Encoding | Kategorikal | `OneHotEncoder(handle_unknown='ignore')` |

Seluruh praproses dibungkus dalam `sklearn.pipeline.Pipeline` sehingga statistik data uji tidak pernah bocor ke proses pelatihan.""")
    c2.markdown("### Konfigurasi 6 Algoritma (Pertemuan 5)")
    c2.dataframe(pd.DataFrame({
        "Model": list(res),
        "Karakteristik": ["Linear probabilistik", "Berbasis jarak", "Margin maksimum non-linear",
                          "Aturan if-else tunggal", "Ensemble bagging", "Ensemble boosting"],
        "Parameter Aktif": [
            f"C = {lr_c} (L2)", f"k = {knn_k}", f"C = {svm_c}, kernel = rbf",
            f"max_depth = {dt_d}", f"n_estimators = {rf_n}, max_depth = {rf_d}",
            f"lr = {gb_lr}, n_estimators = 100"
        ]}), hide_index=True)
    c2.caption("Ubah hyperparameter di sidebar → Pengaturan Model.")
    dist = pd.DataFrame({"Set": ["Latih"] * 2 + ["Uji"] * 2, "Kelas": ["Sehat", "Sakit Jantung"] * 2,
                         "n": [(ytr == 0).sum(), (ytr == 1).sum(), (yte == 0).sum(), (yte == 1).sum()]})
    show(px.bar(dist, x="Set", y="n", color="Kelas", barmode="stack", color_discrete_map=CMAP,
                text="n", title="Proporsi kelas pada split stratified"), st, 320)

# ============================================================================
# 5. Evaluasi Model
# ============================================================================
elif page == PAGES[4]:
    st.title("📈 Evaluasi Model & Analisis Overfitting")
    res, Xtr, Xte, ytr, yte = train_all(test_size, seed, HP)
    keys = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity", "ROC-AUC", "Train Acc", "CV F1", "CV F1 Std"]
    tbl = pd.DataFrame({m: {k: r[k] for k in keys} for m, r in res.items()}).T
    best = tbl["F1-Score"].idxmax()
    k = st.columns(4)
    kpi(k[0], "Model terbaik (F1)", best, f"ROC-AUC {tbl.loc[best,'ROC-AUC']:.3f}", RED)
    kpi(k[1], "Accuracy Uji", f"{tbl.loc[best,'Accuracy']:.1%}", f"Latih: {tbl.loc[best,'Train Acc']:.1%}", NAVY)
    kpi(k[2], "Recall (Sensitivitas)", f"{tbl.loc[best,'Recall']:.1%}", f"Specificity: {tbl.loc[best,'Specificity']:.1%}", TEAL)
    kpi(k[3], "CV F1 (5-Fold)", f"{tbl.loc[best,'CV F1']:.3f}", f"± {tbl.loc[best,'CV F1 Std']:.3f} std", "#e9a23b")
    st.write("")

    t1, t2, t3, t4, t5 = st.tabs(["🏆 Leaderboard & Overfitting", "📉 ROC & PR", "🧮 Confusion & Threshold",
                                  "🔬 Fitur Penting", "📝 Laporan & Tuning"])
    with t1:
        st.dataframe(tbl, column_config={c: st.column_config.ProgressColumn(
            c, min_value=0, max_value=1, format="%.3f") for c in keys if c != "CV F1 Std"})
        st.info("**Analisis Generalisasi (Pertemuan 5):** Model berbasis pohon (Random Forest, Gradient Boosting, Decision Tree) "
                "cenderung mencapai akurasi latih mendekati `1.000` namun turun signifikan pada data uji (*overfitting*). "
                "Sebaliknya, **Logistic Regression** memiliki selisih latih–uji terkecil sehingga paling stabil pada dataset berukuran 303 pasien.")
        c1, c2 = st.columns(2)
        ov_df = tbl[["Train Acc", "Accuracy"]].reset_index().melt("index")
        ov_df["variable"] = ov_df["variable"].map({"Train Acc": "Akurasi Latih", "Accuracy": "Akurasi Uji"})
        show(px.bar(ov_df, x="index", y="value", color="variable", barmode="group",
                    title="Deteksi Overfitting: Akurasi Latih vs Data Uji",
                    labels={"index": "", "value": "Akurasi", "variable": "Set"}), c1, 420)
        rad = go.Figure()
        radar_keys = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity", "ROC-AUC"]
        for m in tbl.index:
            v = tbl.loc[m, radar_keys].tolist()
            rad.add_scatterpolar(r=v + v[:1], theta=radar_keys + radar_keys[:1], name=m, fill="toself", opacity=.35)
        rad.update_layout(polar=dict(radialaxis=dict(range=[.5, 1])), title="Radar Metrik 6 Model")
        show(rad, c2, 420)
    with t2:
        f1, f2 = go.Figure(), go.Figure()
        for m, r in res.items():
            fpr, tpr, _ = roc_curve(yte, r["proba"])
            f1.add_scatter(x=fpr, y=tpr, name=f"{m} (AUC={r['ROC-AUC']:.3f})")
            pr, rc, _ = precision_recall_curve(yte, r["proba"])
            f2.add_scatter(x=rc, y=pr, name=f"{m} (AP={average_precision_score(yte, r['proba']):.3f})")
        f1.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#999"), name="Acak")
        f1.update_layout(title="Kurva ROC (6 Model)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        f2.update_layout(title="Kurva Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
        c1, c2 = st.columns(2)
        show(f1, c1, 440)
        show(f2, c2, 440)
    with t3:
        name = st.selectbox("Model", list(res), index=list(res).index(best))
        thr = st.slider("Ambang klasifikasi (threshold)", 0.05, 0.95, 0.5, 0.05)
        r = res[name]
        pred = (r["proba"] >= thr).astype(int)
        cm = confusion_matrix(yte, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        m = st.columns(5)
        kpi(m[0], "Accuracy", f"{accuracy_score(yte, pred):.3f}", "", NAVY)
        kpi(m[1], "Precision", f"{precision_score(yte, pred, zero_division=0):.3f}", "", TEAL)
        kpi(m[2], "Recall", f"{recall_score(yte, pred):.3f}", "", RED)
        kpi(m[3], "Specificity", f"{tn/(tn+fp) if (tn+fp)>0 else 0:.3f}", "", "#2a6f97")
        kpi(m[4], "F1-Score", f"{f1_score(yte, pred):.3f}", "", "#e9a23b")
        c1, c2 = st.columns(2)
        show(px.imshow(cm, text_auto=True, color_continuous_scale=[[0, "#f7f1e8"], [1, RED]],
                       x=["Pred Sehat", "Pred Sakit"], y=["Aktual Sehat", "Aktual Sakit"],
                       title=f"Confusion Matrix • {name}"), c1, 380)
        sw = pd.DataFrame({"thr": np.arange(.05, .96, .05)})
        sw["Precision"] = [precision_score(yte, r["proba"] >= t, zero_division=0) for t in sw.thr]
        sw["Recall"] = [recall_score(yte, r["proba"] >= t) for t in sw.thr]
        sw["F1"] = [f1_score(yte, r["proba"] >= t) for t in sw.thr]
        show(px.line(sw.melt("thr"), x="thr", y="value", color="variable", markers=True,
                     title="Trade-off Precision, Recall & F1 vs Threshold"), c2, 380)
        st.info(f"TN = {tn} • FP = {fp} • **FN = {fn}** (pasien sakit terlewat) • TP = {tp}. "
                "Pada skrining klinis, False Negative (FN) paling berisiko sehingga ambang batas dapat diturunkan (misal ke 0,35–0,40) untuk menaikkan Recall.")
    with t4:
        name = st.selectbox("Model ", list(res), index=list(res).index(best), key="fi")
        pi = permutation_importance(res[name]["pipe"], Xte, yte, n_repeats=15, random_state=seed,
                                    scoring="f1")
        fi = pd.DataFrame({"Fitur": FEATS, "Penurunan F1": pi.importances_mean,
                           "Std": pi.importances_std}).sort_values("Penurunan F1")
        show(px.bar(fi, x="Penurunan F1", y="Fitur", orientation="h", error_x="Std",
                    color="Penurunan F1", color_continuous_scale=DIV,
                    title=f"Permutation Importance (Penurunan F1) • {name}"), st, 520)
        st.caption("Sejalan dengan domain kardiologi dan Laporan Pertemuan 5, fitur `ca` (penyumbatan pembuluh utama), `cp` (tipe nyeri dada), dan `thal` merupakan prediktor paling dominan.")
    with t5:
        name = st.selectbox("Model  ", list(res), index=list(res).index(best), key="rp")
        rep = pd.DataFrame(classification_report(yte, res[name]["pred"], target_names=["Sehat", "Sakit"],
                                                 output_dict=True)).T.round(3)
        st.dataframe(rep)
        st.markdown("#### Catatan Hyperparameter Tuning (GridSearchCV 5-Fold)")
        st.markdown("- Pencarian grid pada **Logistic Regression** menghasilkan parameter optimal `C = 1.0` dengan penalti `L2` (sama dengan konfigurasi standar, CV F1 = `0.815`).\n"
                    "- Simpangan baku antar fold berkisar antara `0.024` hingga `0.061` karena ukuran data uji yang kecil (61 pasien, di mana 1 prediksi mengubah akurasi ~1,6%).")
        st.download_button("⬇️ Unduh leaderboard lengkap (CSV)", tbl.round(4).to_csv(), "leaderboard_6_model.csv")

# ============================================================================
# 6. Prediksi Pasien
# ============================================================================
elif page == PAGES[5]:
    st.title("🩺 Prediksi Risiko Pasien")
    res, Xtr, Xte, ytr, yte = train_all(test_size, seed, HP)
    prof = {}
    for cls in (0, 1):
        sub = df[df[TARGET] == cls]
        p = {c: float(sub[c].median()) for c in NUM_COLS}
        p.update({c: int(sub[c].mode().iloc[0]) for c in CAT_COLS})
        p["age"], p["trestbps"], p["chol"], p["thalach"] = (int(p[k]) for k in ("age", "trestbps", "chol", "thalach"))
        prof[cls] = p
    defaults = dict(prof[0])

    def setp(cls):
        for k_, v in prof[cls].items():
            st.session_state["in_" + k_] = v

    for k_, v in defaults.items():
        st.session_state.setdefault("in_" + k_, v)

    tab_s, tab_b = st.tabs(["👤 Simulasi Satu Pasien", "📁 Prediksi Batch (CSV)"])
    with tab_s:
        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("Isi profil khas sehat", on_click=setp, args=(0,))
        b2.button("Isi profil khas sakit", on_click=setp, args=(1,))
        left, right = st.columns([1, 1.15])
        with left:
            st.markdown("#### Parameter Klinis Pasien")
            a, b = st.columns(2)
            age = a.number_input("Usia", 20, 90, key="in_age")
            sex = b.selectbox("Kelamin", [0, 1], format_func=SEXL.get, key="in_sex")
            cp = a.selectbox("Nyeri dada (cp)", [0, 1, 2, 3], key="in_cp")
            trestbps = b.number_input("Tekanan darah", 80, 220, key="in_trestbps")
            chol = a.number_input("Kolesterol", 100, 600, key="in_chol")
            fbs = b.selectbox("Gula puasa >120", [0, 1], format_func=YN.get, key="in_fbs")
            restecg = a.selectbox("EKG istirahat", [0, 1, 2], key="in_restecg")
            thalach = b.number_input("Denyut maks", 60, 220, key="in_thalach")
            exang = a.selectbox("Angina olahraga", [0, 1], format_func=YN.get, key="in_exang")
            oldpeak = b.number_input("Oldpeak", 0.0, 7.0, step=0.1, key="in_oldpeak")
            slope = a.selectbox("Slope", [0, 1, 2], key="in_slope")
            ca = b.selectbox("Pembuluh (ca)", [0, 1, 2, 3], key="in_ca")
            thal = a.selectbox("Thal", [1, 2, 3], key="in_thal")
        x = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                               restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
                               slope=slope, ca=ca, thal=thal)])[FEATS]
        probs = {m: float(r["pipe"].predict_proba(x)[0, 1]) for m, r in res.items()}
        mname = right.selectbox("Model utama", list(res), index=0)
        p = probs[mname]
        lvl, colr = (("RISIKO RENDAH", TEAL) if p < .4 else ("RISIKO SEDANG", "#e9a23b") if p < .6
                     else ("RISIKO TINGGI", RED))
        with right:
            st.markdown(f'<div class="result" style="background:{colr}"><span>{lvl}</span>'
                        f'<h2>{LABEL[int(p >= .5)]} • {p:.1%}</h2></div>', unsafe_allow_html=True)
            g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY},
                                              "steps": [{"range": [0, 40], "color": "#bfe6e0"},
                                                        {"range": [40, 60], "color": "#fbe3b3"},
                                                        {"range": [60, 100], "color": "#f4b6bf"}]}))
            show(g, right, 250)
        st.markdown("#### Konsensus (Voting) 6 Model")
        v = pd.DataFrame({"Model": list(probs), "Probabilitas sakit": list(probs.values())})
        v["Prediksi"] = np.where(v["Probabilitas sakit"] >= .5, "Sakit Jantung", "Sehat")
        c1, c2 = st.columns([1, 1.2])
        c1.dataframe(v, hide_index=True, column_config={"Probabilitas sakit": st.column_config.ProgressColumn(
            min_value=0, max_value=1, format="%.3f")})
        c1.caption(f"{(v.Prediksi=='Sakit Jantung').sum()} dari {len(v)} model memprediksi sakit jantung.")
        mn, mx = df[NUM_COLS].min(), df[NUM_COLS].max()
        nz = lambda s: ((s - mn) / (mx - mn)).tolist()
        rad = go.Figure()
        for nm, ser, col in [("Pasien", x.iloc[0][NUM_COLS].astype(float), NAVY),
                             ("Rata-rata sehat", df[df[TARGET] == 0][NUM_COLS].mean(), TEAL),
                             ("Rata-rata sakit", df[df[TARGET] == 1][NUM_COLS].mean(), RED)]:
            vals = nz(ser)
            rad.add_scatterpolar(r=vals + vals[:1], theta=NUM_COLS + NUM_COLS[:1], name=nm,
                                 line=dict(color=col), fill="toself" if nm == "Pasien" else None, opacity=.6)
        rad.update_layout(title="Profil pasien vs populasi (ternormalisasi)")
        show(rad, c2, 380)
        rep = x.assign(prediksi=LABEL[int(p >= .5)], probabilitas=round(p, 4), model=mname)
        st.download_button("⬇️ Unduh hasil prediksi (CSV)", rep.to_csv(index=False), "hasil_prediksi.csv")
    with tab_b:
        st.markdown("Unggah CSV dengan kolom: `" + ", ".join(FEATS) + "`")
        st.download_button("Unduh template CSV", df[FEATS].head(5).to_csv(index=False), "template.csv")
        up = st.file_uploader("File CSV", type="csv")
        if up is not None:
            try:
                bt = clean(pd.read_csv(up))
                miss_c = [c for c in FEATS if c not in bt.columns]
                if miss_c:
                    st.error(f"Kolom belum ada: {miss_c}")
                else:
                    mb = st.selectbox("Model batch", list(res), index=0)
                    pb = res[mb]["pipe"].predict_proba(bt[FEATS])[:, 1]
                    out = bt.assign(probabilitas=pb.round(4), prediksi=np.where(pb >= .5, "Sakit Jantung", "Sehat"))
                    st.dataframe(out)
                    show(px.histogram(out, x="probabilitas", color="prediksi", nbins=20,
                                      color_discrete_map={"Sehat": TEAL, "Sakit Jantung": RED},
                                      title="Distribusi probabilitas"), st, 320)
                    st.download_button("⬇️ Unduh hasil batch", out.to_csv(index=False), "hasil_batch.csv")
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")

# ============================================================================
# 7. Tentang Proyek
# ============================================================================
else:
    st.title("ℹ️ Tentang Proyek & Referensi Praktikum")
    st.markdown("""
**CardioScope** adalah proyek kelompok mata kuliah **Machine Learning** (**Regu Tulip** — Program Studi Teknik Informatika, Fakultas Ilmu Komputer, **Universitas Pamulang**, Tahun Akademik 2025/2026).

### Anggota Kelompok
- **Fiki Ardiansyah** (241011400733)
- **Krisna Irawan Saputra** (241011400791)
- **Gunawan Arya Widiantoro** (241011402003)

### Integrasi Materi Praktikum
1. **Pertemuan 4 (Bagian 1) — 10 Masalah Kritis EDA:** Audit *data leakage* via Pipeline, koreksi *skewness* (`oldpeak`) dengan Yeo-Johnson, mitigasi MNAR, deteksi multikolinearitas (VIF), paradoks akurasi, korelasi non-linear Spearman/MI, penghapusan ID unik, deteksi outlier resisten Modified Z-Score (Median/MAD), segmentasi klaster K-Means, dan pelestarian sinyal klinis valid.
2. **Pertemuan 4 (Bagian 2) — Reduksi Dimensi PCA:** Ekstraksi komponen utama pada 20 fitur hasil *One-Hot Encoding*, analisis *Scree Plot* (12 komponen untuk 80% varians; 16 komponen untuk 95% varians), serta interpretasi sumbu aktivitas jantung (PC1) dan demografi (PC2).
3. **Pertemuan 5 — Pemodelan & Evaluasi Klasifikasi:** Komparasi 6 algoritma (Logistic Regression, KNN, SVM RBF, Decision Tree, Random Forest, Gradient Boosting), analisis *overfitting* latih vs. uji, evaluasi 5-Fold Stratified Cross-Validation, penekanan metrik *Recall* & *Specificity* medis, serta *Permutation Importance*.

### Referensi
- Dua, D., & Graff, C. (2019). *UCI Machine Learning Repository: Heart Disease Data Set*. University of California, Irvine.
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
- Hastie, T., Tibshirani, R., & Friedman, R. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
""")