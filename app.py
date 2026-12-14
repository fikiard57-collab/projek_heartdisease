"""
Heart Disease (Cleveland) - Dashboard Klasifikasi Biner dengan Streamlit
Mata Kuliah : Machine Learning | Kelompok : Regu Tulip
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
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
.hero p {color:#d9d2c6; max-width:720px; font-size:1.02rem; margin:0 0 6px;}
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
.pill {display:inline-block; padding:5px 14px; border-radius:99px; font-weight:600; font-size:.85rem; color:#fff;}
.result {border-radius:18px; padding:22px 26px; color:#fff; margin-bottom:10px;}
.result h2 {color:#fff; margin:0; font-size:1.9rem;}
.stTabs [data-baseweb="tab-list"] {gap:6px;}
.stTabs [data-baseweb="tab"] {background:#f2e9df; border-radius:10px 10px 0 0; padding:8px 18px;}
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
# Konstanta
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
             "Numerik/Diskrit", "Kategorikal", "Biner (target)"],
    "Keterangan": [
        "Usia pasien (tahun)", "Jenis kelamin (0 = perempuan, 1 = laki-laki)",
        "Jenis nyeri dada (0-3)", "Tekanan darah istirahat (mmHg)",
        "Kolesterol serum (mg/dL)", "Gula darah puasa > 120 mg/dL (1 = ya)",
        "Hasil EKG istirahat (0-2)", "Denyut jantung maksimum (bpm)",
        "Angina akibat olahraga (1 = ya)", "Depresi ST akibat olahraga",
        "Kemiringan segmen ST (0-2)", "Jumlah pembuluh utama via fluoroskopi (0-3)",
        "Hasil thalium (1-3)", "0 = tidak ada penyakit, 1 = ada penyakit"]})


# ============================================================================
# Data & model
# ============================================================================
@st.cache_data
def load_raw():
    return pd.read_csv(Path(__file__).parent / "data" / "heart.csv")


def clean(df):
    d = df.copy()
    d.loc[d["ca"] == 4, "ca"] = np.nan
    d.loc[d["thal"] == 0, "thal"] = np.nan
    return d


def make_models(hp):
    c, dt_d, rf_n, rf_d, k = hp
    return {
        "Logistic Regression": LogisticRegression(C=c, max_iter=2000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=dt_d, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=rf_n, max_depth=rf_d, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=k),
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
    out = {}
    for name, model in make_models(hp).items():
        pipe = build_pipeline(model).fit(Xtr, ytr)
        pred, proba = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
        out[name] = {
            "pipe": pipe, "pred": pred, "proba": proba,
            "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred),
            "Recall": recall_score(yte, pred), "F1-Score": f1_score(yte, pred),
            "ROC-AUC": roc_auc_score(yte, proba),
            "CV Acc": cross_val_score(build_pipeline(make_models(hp)[name]), X, y,
                                      cv=skf, scoring="accuracy").mean()}
    return out, Xtr, Xte, ytr, yte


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
    dt_d = st.slider("Decision Tree: max_depth", 2, 10, 4)
    rf_n = st.select_slider("Random Forest: n_estimators", [50, 100, 200, 300, 500], 300)
    rf_d = st.slider("Random Forest: max_depth", 2, 12, 6)
    knn_k = st.slider("KNN: k", 1, 25, 7, 2)
HP = (lr_c, dt_d, rf_n, rf_d, knn_k)
st.sidebar.caption("Krisna Irawan Saputra • Fiki Ardiansyah • Gunawan Arya Widiantoro")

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
    st.markdown(f"""<div class="hero"><span class="tag">Machine Learning • UAS</span>
    <h1>CardioScope</h1>
    <p>Dashboard prediksi penyakit jantung berbasis dataset Heart Disease Cleveland (UCI).
    Dari eksplorasi data, preprocessing, perbandingan empat model, hingga prediksi risiko per pasien.</p>
    {ECG}</div>""", unsafe_allow_html=True)

    k = st.columns(5)
    kpi(k[0], "Pasien", len(df), "baris data", NAVY)
    kpi(k[1], "Fitur", len(FEATS), "5 numerik • 8 kategorikal", "#2a6f97")
    kpi(k[2], "Sakit Jantung", f"{(df[TARGET]==1).mean():.0%}", f"{int((df[TARGET]==1).sum())} pasien", RED)
    kpi(k[3], "Sehat", f"{(df[TARGET]==0).mean():.0%}", f"{int((df[TARGET]==0).sum())} pasien", TEAL)
    kpi(k[4], "Rata-rata usia", f"{df.age.mean():.1f}", "tahun", "#e9a23b")
    st.write("")

    c1, c2, c3 = st.columns([1, 1.3, 1.3])
    vc = d["Kelas"].value_counts().reset_index()
    vc.columns = ["Kelas", "Jumlah"]
    show(px.pie(vc, names="Kelas", values="Jumlah", hole=.62, color="Kelas",
                color_discrete_map=CMAP, title="Komposisi kelas"), c1, 320)
    show(px.histogram(d, x="age", color="Kelas", nbins=20, barmode="overlay", opacity=.7,
                      color_discrete_map=CMAP, title="Sebaran usia"), c2, 320)
    gx = d.assign(Kelamin=d["sex"].map(SEXL)).groupby(["Kelamin", "Kelas"]).size().reset_index(name="n")
    show(px.bar(gx, x="Kelamin", y="n", color="Kelas", barmode="group", color_discrete_map=CMAP,
                title="Jenis kelamin vs kelas", text="n"), c3, 320)

    st.subheader("Alur kerja")
    s = st.columns(5)
    for col, (n, t, desc) in zip(s, [
            ("01", "Data Quality", "Missing, duplikat, outlier IQR"),
            ("02", "EDA", "Distribusi, korelasi, pola risiko"),
            ("03", "Preprocessing", "Imputasi, scaling, One-Hot"),
            ("04", "Modeling", "4 algoritma + cross validation"),
            ("05", "Evaluasi", "Metrik, ROC/PR, threshold")]):
        col.markdown(f'<div class="step"><span class="n">LANGKAH {n}</span><br><b>{t}</b>'
                     f'<br><span style="color:#7a7467;font-size:.88rem">{desc}</span></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.warning("Aplikasi ini untuk pembelajaran, bukan alat diagnosis medis.")

# ============================================================================
# 2. Dataset & Kualitas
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
    kpi(k[1], "Missing value", int(miss.sum()), f"{miss.sum()/df[FEATS].size:.2%} dari sel", "#e9a23b")
    kpi(k[2], "Duplikat", dup, "baris", "#2a6f97")
    kpi(k[3], "Outlier (IQR)", nout, "pada 5 fitur numerik", RED)
    st.write("")

    t1, t2, t3, t4, t5 = st.tabs(["🔎 Explorer", "📖 Data Dictionary", "🧹 Missing & Duplikat",
                                  "📦 Outlier", "📐 Statistik"])
    with t1:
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
    with t2:
        st.dataframe(DESKRIPSI, hide_index=True)
    with t3:
        c1, c2 = st.columns(2)
        mt = miss.reset_index()
        mt.columns = ["Fitur", "Missing"]
        show(px.bar(mt, x="Fitur", y="Missing", text="Missing", title="Missing value per fitur"), c1, 320)
        c1.caption("Kode `ca = 4` dan `thal = 0` dianggap missing, diisi modus di dalam pipeline.")
        c2.markdown("**Baris duplikat**")
        c2.dataframe(df[df.duplicated(keep=False)] if dup else pd.DataFrame({"info": ["Tidak ada duplikat"]}))
    with t4:
        rows = []
        for c in NUM_COLS:
            q1, q3 = df[c].quantile([.25, .75])
            i = q3 - q1
            lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
            rows.append({"Fitur": c, "Batas bawah": round(lo, 2), "Batas atas": round(hi, 2),
                         "Outlier": int(((df[c] < lo) | (df[c] > hi)).sum())})
        c1, c2 = st.columns([1, 1.5])
        c1.dataframe(pd.DataFrame(rows), hide_index=True)
        c1.caption("Outlier tidak dihapus karena nilai ekstrem dapat bermakna klinis.")
        f = c1.selectbox("Fitur", NUM_COLS)
        show(px.box(d, x="Kelas", y=f, color="Kelas", points="all", color_discrete_map=CMAP,
                    title=f"Boxplot {f}"), c2, 400)
    with t5:
        st.dataframe(df[NUM_COLS + ["ca"]].describe().T.round(2).assign(
            skew=df[NUM_COLS + ["ca"]].skew().round(2)))
        st.caption("Skew positif besar (mis. oldpeak) menandakan distribusi miring ke kanan.")

# ============================================================================
# 3. EDA
# ============================================================================
elif page == PAGES[2]:
    st.title("📊 Eksplorasi Data (EDA)")
    t1, t2, t3, t4, t5 = st.tabs(["🎯 Target & Demografi", "🔢 Numerik", "🏷️ Kategorikal",
                                  "🔗 Korelasi", "💡 Insight"])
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
                        hover_data=FEATS,
                        title=f"{x} vs {y}"), st, 440)
        show(px.scatter_matrix(d, dimensions=NUM_COLS, color="Kelas", color_discrete_map=CMAP,
                               title="Scatter matrix fitur numerik"), st, 620)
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
        f = st.selectbox("Detail fitur", CAT_COLS)
        ct = d.groupby([f, "Kelas"]).size().reset_index(name="n")
        show(px.bar(ct, x=f, y="n", color="Kelas", barmode="group", color_discrete_map=CMAP,
                    text="n", title=f"Sebaran {f} per kelas"))
    with t4:
        corr = df.corr(numeric_only=True)
        c1, c2 = st.columns([1.4, 1])
        show(px.imshow(corr.round(2), text_auto=True, aspect="auto", color_continuous_scale=DIV,
                       zmin=-1, zmax=1, title="Heatmap korelasi"), c1, 560)
        ct = corr[TARGET].drop(TARGET).sort_values()
        show(px.bar(ct, orientation="h", color=ct, color_continuous_scale=DIV, range_color=[-.6, .6],
                    title="Korelasi terhadap target", labels={"value": "r", "index": ""}), c2, 560)
        show(px.parallel_coordinates(df.dropna(), color=TARGET, dimensions=NUM_COLS + ["ca"],
                                     color_continuous_scale=[TEAL, RED],
                                     title="Parallel coordinates"), st, 420)
    with t5:
        ct = df.corr(numeric_only=True)[TARGET].drop(TARGET)
        top = ct.abs().sort_values(ascending=False).head(4).index
        st.markdown("#### Temuan otomatis")
        for f in top:
            arah = "meningkat" if ct[f] > 0 else "menurun"
            st.markdown(f"- **{f}** (r = {ct[f]:+.2f}): peluang penyakit jantung cenderung **{arah}** "
                        f"seiring naiknya nilai {f}.")
        m = d.groupby("Kelas")[NUM_COLS].mean().round(1)
        st.markdown("#### Rata-rata fitur numerik per kelas")
        st.dataframe(m)

# ============================================================================
# 4. Modeling
# ============================================================================
elif page == PAGES[3]:
    st.title("⚙️ Preprocessing & Modeling")
    res, Xtr, Xte, ytr, yte = train_all(test_size, seed, HP)
    k = st.columns(4)
    kpi(k[0], "Data latih", len(Xtr), f"{1-test_size:.0%}", NAVY)
    kpi(k[1], "Data uji", len(Xte), f"{test_size:.0%}", "#2a6f97")
    kpi(k[2], "Model", len(res), "algoritma", TEAL)
    kpi(k[3], "Validasi", "5-Fold", "Stratified CV", RED)
    st.write("")
    c1, c2 = st.columns(2)
    c1.markdown("### Pipeline preprocessing")
    c1.markdown(f"""| Tahap | Fitur | Perlakuan |
|---|---|---|
| Imputasi | numerik | median |
| Scaling | `{', '.join(NUM_COLS)}` | StandardScaler |
| Imputasi | kategorikal | modus |
| Encoding | `{', '.join(CAT_COLS)}` | One-Hot |

Semua tahap berada dalam satu `Pipeline` sehingga tidak ada *data leakage*.""")
    c2.markdown("### Hyperparameter aktif")
    c2.dataframe(pd.DataFrame({
        "Model": list(res), "Parameter": [f"C = {lr_c}", f"max_depth = {dt_d}",
                                          f"n_estimators = {rf_n}, max_depth = {rf_d}", f"k = {knn_k}"]}),
        hide_index=True)
    c2.caption("Ubah di sidebar → Pengaturan Model. Hasil otomatis dilatih ulang.")
    dist = pd.DataFrame({"Set": ["Latih"] * 2 + ["Uji"] * 2, "Kelas": ["Sehat", "Sakit Jantung"] * 2,
                         "n": [(ytr == 0).sum(), (ytr == 1).sum(), (yte == 0).sum(), (yte == 1).sum()]})
    show(px.bar(dist, x="Set", y="n", color="Kelas", barmode="stack", color_discrete_map=CMAP,
                text="n", title="Proporsi kelas pada split stratified"), st, 320)

# ============================================================================
# 5. Evaluasi
# ============================================================================
elif page == PAGES[4]:
    st.title("📈 Evaluasi Model")
    res, Xtr, Xte, ytr, yte = train_all(test_size, seed, HP)
    keys = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CV Acc"]
    tbl = pd.DataFrame({m: {k: r[k] for k in keys} for m, r in res.items()}).T
    best = tbl["F1-Score"].idxmax()
    k = st.columns(4)
    kpi(k[0], "Model terbaik (F1)", best, "", RED)
    kpi(k[1], "Accuracy", f"{tbl.loc[best,'Accuracy']:.1%}", "data uji", NAVY)
    kpi(k[2], "Recall", f"{tbl.loc[best,'Recall']:.1%}", "sensitivitas", TEAL)
    kpi(k[3], "ROC-AUC", f"{tbl.loc[best,'ROC-AUC']:.3f}", "", "#e9a23b")
    st.write("")

    t1, t2, t3, t4, t5 = st.tabs(["🏆 Leaderboard", "📉 ROC & PR", "🧮 Confusion & Threshold",
                                  "🔬 Fitur Penting", "📝 Laporan"])
    with t1:
        st.dataframe(tbl, column_config={c: st.column_config.ProgressColumn(
            c, min_value=0, max_value=1, format="%.3f") for c in keys})
        rad = go.Figure()
        for m in tbl.index:
            v = tbl.loc[m, keys[:5]].tolist()
            rad.add_scatterpolar(r=v + v[:1], theta=keys[:5] + keys[:1], name=m, fill="toself", opacity=.45)
        rad.update_layout(polar=dict(radialaxis=dict(range=[.5, 1])), title="Radar metrik")
        c1, c2 = st.columns(2)
        show(rad, c1, 440)
        show(px.bar(tbl.reset_index().melt("index"), x="index", y="value", color="variable",
                    barmode="group", labels={"index": "", "value": "Skor", "variable": "Metrik"},
                    title="Perbandingan metrik"), c2, 440)
    with t2:
        f1, f2 = go.Figure(), go.Figure()
        for m, r in res.items():
            fpr, tpr, _ = roc_curve(yte, r["proba"])
            f1.add_scatter(x=fpr, y=tpr, name=f"{m} ({r['ROC-AUC']:.3f})")
            pr, rc, _ = precision_recall_curve(yte, r["proba"])
            f2.add_scatter(x=rc, y=pr, name=f"{m} ({average_precision_score(yte, r['proba']):.3f})")
        f1.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#999"), name="Acak")
        f1.update_layout(title="Kurva ROC", xaxis_title="FPR", yaxis_title="TPR")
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
        m = st.columns(4)
        kpi(m[0], "Accuracy", f"{accuracy_score(yte, pred):.3f}", "", NAVY)
        kpi(m[1], "Precision", f"{precision_score(yte, pred, zero_division=0):.3f}", "", TEAL)
        kpi(m[2], "Recall", f"{recall_score(yte, pred):.3f}", "", RED)
        kpi(m[3], "F1-Score", f"{f1_score(yte, pred):.3f}", "", "#e9a23b")
        c1, c2 = st.columns(2)
        show(px.imshow(cm, text_auto=True, color_continuous_scale=[[0, "#f7f1e8"], [1, RED]],
                       x=["Pred Sehat", "Pred Sakit"], y=["Aktual Sehat", "Aktual Sakit"],
                       title="Confusion matrix"), c1, 380)
        sw = pd.DataFrame({"thr": np.arange(.05, .96, .05)})
        sw["Precision"] = [precision_score(yte, r["proba"] >= t, zero_division=0) for t in sw.thr]
        sw["Recall"] = [recall_score(yte, r["proba"] >= t) for t in sw.thr]
        sw["F1"] = [f1_score(yte, r["proba"] >= t) for t in sw.thr]
        show(px.line(sw.melt("thr"), x="thr", y="value", color="variable", markers=True,
                     title="Metrik vs threshold"), c2, 380)
        st.info(f"TN = {tn} • FP = {fp} • **FN = {fn}** (pasien sakit terlewat) • TP = {tp}. "
                "Pada kasus medis, FN sebaiknya ditekan dengan menurunkan threshold (recall naik).")
    with t4:
        name = st.selectbox("Model ", list(res), index=list(res).index(best), key="fi")
        pi = permutation_importance(res[name]["pipe"], Xte, yte, n_repeats=15, random_state=seed,
                                    scoring="roc_auc")
        fi = pd.DataFrame({"Fitur": FEATS, "Penting": pi.importances_mean,
                           "Std": pi.importances_std}).sort_values("Penting")
        show(px.bar(fi, x="Penting", y="Fitur", orientation="h", error_x="Std",
                    color="Penting", color_continuous_scale=DIV,
                    title=f"Permutation importance (ΔAUC) • {name}"), st, 520)
    with t5:
        name = st.selectbox("Model  ", list(res), index=list(res).index(best), key="rp")
        rep = pd.DataFrame(classification_report(yte, res[name]["pred"], target_names=["Sehat", "Sakit"],
                                                 output_dict=True)).T.round(3)
        st.dataframe(rep)
        st.download_button("⬇️ Unduh leaderboard (CSV)", tbl.round(4).to_csv(), "leaderboard.csv")

# ============================================================================
# 6. Prediksi
# ============================================================================
elif page == PAGES[5]:
    st.title("🩺 Prediksi Pasien")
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

    tab_s, tab_b = st.tabs(["👤 Satu pasien", "📁 Batch (CSV)"])
    with tab_s:
        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("Profil khas sehat", on_click=setp, args=(0,))
        b2.button("Profil khas sakit", on_click=setp, args=(1,))
        left, right = st.columns([1, 1.15])
        with left:
            st.markdown("#### Data pasien")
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
        mname = right.selectbox("Model utama", list(res), index=2)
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
        st.markdown("#### Voting semua model")
        v = pd.DataFrame({"Model": list(probs), "Probabilitas sakit": list(probs.values())})
        v["Prediksi"] = np.where(v["Probabilitas sakit"] >= .5, "Sakit Jantung", "Sehat")
        c1, c2 = st.columns([1, 1.2])
        c1.dataframe(v, hide_index=True, column_config={"Probabilitas sakit": st.column_config.ProgressColumn(
            min_value=0, max_value=1, format="%.3f")})
        c1.caption(f"{(v.Prediksi=='Sakit Jantung').sum()} dari 4 model memprediksi sakit jantung.")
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
        st.caption("Hasil bersifat edukatif dan bukan pengganti diagnosis dokter.")
    with tab_b:
        st.markdown("Unggah CSV dengan kolom: `" + ", ".join(FEATS) + "`")
        st.download_button("Unduh template", df[FEATS].head(5).to_csv(index=False), "template.csv")
        up = st.file_uploader("File CSV", type="csv")
        if up is not None:
            try:
                bt = clean(pd.read_csv(up))
                miss_c = [c for c in FEATS if c not in bt.columns]
                if miss_c:
                    st.error(f"Kolom belum ada: {miss_c}")
                else:
                    mb = st.selectbox("Model batch", list(res), index=2)
                    pb = res[mb]["pipe"].predict_proba(bt[FEATS])[:, 1]
                    out = bt.assign(probabilitas=pb.round(4), prediksi=np.where(pb >= .5, "Sakit Jantung", "Sehat"))
                    st.dataframe(out)
                    show(px.histogram(out, x="probabilitas", color="prediksi", nbins=20,
                                      color_discrete_map={"Sehat": TEAL, "Sakit Jantung": RED},
                                      title="Distribusi probabilitas"), st, 320)
                    st.download_button("⬇️ Unduh hasil", out.to_csv(index=False), "hasil_batch.csv")
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")

# ============================================================================
# 7. Tentang
# ============================================================================
else:
    st.title("ℹ️ Tentang Proyek")
    st.markdown("""
**CardioScope** adalah proyek UAS Machine Learning (Kelompok **Regu Tulip**) untuk klasifikasi biner
penyakit jantung memakai dataset Heart Disease Cleveland dari UCI Machine Learning Repository.

**Anggota:** Krisna Irawan Saputra (241011400791) • Fiki Ardiansyah (241011400733) •
Gunawan Arya Widiantoro (241011402003)

**Teknologi:** Python, Streamlit, scikit-learn, pandas, Plotly.

**Catatan etika:** model dilatih pada 303 pasien sehingga terbatas; jangan dipakai untuk keputusan klinis.
""")
