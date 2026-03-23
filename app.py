"""
╔══════════════════════════════════════════════════════════════╗
║   ICFES Saber 11° — Aprendizaje No Supervisado              ║
║   Dashboard interactivo de Clustering                        ║
║   Ejecutar: streamlit run app.py                             ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import glob
import warnings
warnings.filterwarnings("ignore")

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib
import matplotlib.pyplot as plt
import io, base64

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ICFES Saber 11° · Clustering",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS personalizado
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --border: #30363d;
    --accent: #f0b429;
    --accent2: #58a6ff;
    --accent3: #3fb950;
    --text: #e6edf3;
    --muted: #8b949e;
  }

  html, body, .stApp { background-color: var(--bg) !important; color: var(--text) !important; }
  
  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
  }
  section[data-testid="stSidebar"] * { color: var(--text) !important; }

  /* Títulos */
  h1 { font-family: 'Space Mono', monospace !important; color: var(--accent) !important;
       letter-spacing: -1px; font-size: 1.9rem !important; }
  h2, h3 { font-family: 'DM Sans', sans-serif !important; color: var(--text) !important; }
  
  /* Métricas */
  div[data-testid="metric-container"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
  }
  div[data-testid="metric-container"] label { color: var(--muted) !important; font-size: 0.75rem !important; }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: var(--accent) !important; font-family: 'Space Mono', monospace !important; font-size: 1.6rem !important;
  }

  /* Tabs */
  div[data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 8px; border: 1px solid var(--border); }
  button[data-baseweb="tab"] { color: var(--muted) !important; font-family: 'DM Sans', sans-serif !important; }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important; border-bottom: 2px solid var(--accent) !important;
  }

  /* Sliders & inputs */
  .stSlider > div { color: var(--text) !important; }
  div[data-testid="stSelectbox"] > div { background: var(--surface) !important; border-color: var(--border) !important; }

  /* Expander */
  details { background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; }
  
  /* Divider */
  hr { border-color: var(--border) !important; }

  /* Badge pills */
  .pill {
    display: inline-block; padding: 2px 10px; border-radius: 20px;
    font-size: 0.72rem; font-family: 'Space Mono', monospace;
    background: rgba(240,180,41,0.15); color: var(--accent); border: 1px solid rgba(240,180,41,0.3);
    margin: 2px;
  }
  .pill-blue { background: rgba(88,166,255,0.15) !important; color: var(--accent2) !important; border-color: rgba(88,166,255,0.3) !important; }
  .pill-green { background: rgba(63,185,80,0.15) !important; color: var(--accent3) !important; border-color: rgba(63,185,80,0.3) !important; }

  /* Upload area */
  div[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 10px;
  }

  /* Cards de cluster */
  .cluster-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 6px 0;
  }
  .cluster-card-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: var(--accent);
    margin-bottom: 4px;
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PALETA PLOTLY coherente con el tema oscuro
# ─────────────────────────────────────────────────────────────────────────────
COLORS = [
    "#f0b429", "#58a6ff", "#3fb950", "#f78166",
    "#d2a8ff", "#ffa657", "#79c0ff", "#56d364",
    "#ff7b72", "#e3b341"
]
PLOTLY_TEMPLATE = "plotly_dark"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file_bytes, file_name):
    if file_name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(file_bytes))
    else:
        return pd.read_csv(io.BytesIO(file_bytes), low_memory=False)


def detect_score_cols(df):
    score_cols = [c for c in df.columns if "PUNT_" in c.upper() and "GLOBAL" not in c.upper()]
    if not score_cols:
        keywords = ["MATEMATICA", "LECTURA", "CIENCIAS", "SOCIALES", "INGLES",
                    "NATURALES", "CIUDADANAS", "CRITICA"]
        score_cols = [c for c in df.columns
                      if any(k in c.upper() for k in keywords)
                      and df[c].dtype in ["float64", "int64", "float32", "int32"]]
    return score_cols


def short_label(col):
    return (col.replace("PUNT_", "")
               .replace("LECTURA_CRITICA", "Lectura")
               .replace("MATEMATICAS", "Matemáticas")
               .replace("MATEMATICA", "Matemáticas")
               .replace("CIENCIAS_NATURALES", "C. Naturales")
               .replace("SOCIALES_CIUDADANAS", "Sociales")
               .replace("INGLES", "Inglés")
               .replace("_", " ").title())


@st.cache_data(show_spinner=False)
def prepare_data(df_json, score_cols, max_rows=50_000):
    df = pd.read_json(io.StringIO(df_json))
    X = df[score_cols].dropna()
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled


@st.cache_data(show_spinner=False)
def compute_elbow_silhouette(X_scaled_bytes, k_max=10):
    X_scaled = np.frombuffer(X_scaled_bytes, dtype=np.float64).reshape(-1, len_cols_cache)
    inertias, silhouettes = [], []
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42, max_iter=300)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)), random_state=42)
        silhouettes.append(sil)
    return inertias, silhouettes


@st.cache_data(show_spinner=False)
def run_kmeans(X_scaled_bytes, k, ncols):
    X_scaled = np.frombuffer(X_scaled_bytes, dtype=np.float64).reshape(-1, ncols)
    km = KMeans(n_clusters=k, init="k-means++", n_init=15, random_state=42, max_iter=500)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)), random_state=42)
    return labels, sil, km.inertia_


@st.cache_data(show_spinner=False)
def run_agglomerative(X_scaled_bytes, k, ncols):
    X_scaled = np.frombuffer(X_scaled_bytes, dtype=np.float64).reshape(-1, ncols)
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = agg.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)), random_state=42)
    return labels, sil


@st.cache_data(show_spinner=False)
def run_pca(X_scaled_bytes, ncols):
    X_scaled = np.frombuffer(X_scaled_bytes, dtype=np.float64).reshape(-1, ncols)
    pca = PCA(n_components=min(3, ncols), random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca.explained_variance_ratio_


@st.cache_data(show_spinner=False)
def compute_dendrogram(X_scaled_bytes, ncols, n_sample=1500):
    X_scaled = np.frombuffer(X_scaled_bytes, dtype=np.float64).reshape(-1, ncols)
    idx = np.random.default_rng(42).choice(len(X_scaled), min(n_sample, len(X_scaled)), replace=False)
    Z = linkage(X_scaled[idx], method="ward")
    return Z


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎓 ICFES · Saber 11°")
    st.markdown('<span class="pill">Aprendizaje No Supervisado</span>', unsafe_allow_html=True)
    st.markdown("---")

    uploaded = st.file_uploader(
        "📂 Cargar dataset",
        type=["xlsx", "csv"],
        help="Acepta Saber11_Limpio.xlsx o cualquier CSV del taller 1",
    )

    st.markdown("---")
    st.markdown("#### ⚙️ Parámetros de Clustering")

    k_min, k_max = st.slider("Rango de K para evaluar", 2, 15, (2, 10))
    algorithm = st.selectbox("Algoritmo principal", ["K-Means", "Jerárquico Ward", "Ambos"])
    k_final = st.slider("K final para modelado", 2, 15, 4)
    max_rows = st.select_slider("Máx. registros", [10_000, 25_000, 50_000, 100_000], value=50_000)

    st.markdown("---")
    st.markdown("#### 🎨 Visualización PCA")
    pca_3d = st.toggle("Vista 3D (si hay ≥3 áreas)", value=False)

    st.markdown("---")
    st.caption("Taller · Aprendizaje No Supervisado")
    st.caption("Dataset: ICFES Saber 11° — 3 cohortes")


# ─────────────────────────────────────────────────────────────────────────────
# CABECERA
# ─────────────────────────────────────────────────────────────────────────────
col_title, col_badges = st.columns([3, 1])
with col_title:
    st.markdown("# ICFES · Saber 11° Clustering")
    st.markdown(
        '<span class="pill">K-Means</span>'
        '<span class="pill pill-blue">Jerárquico Ward</span>'
        '<span class="pill pill-green">PCA</span>'
        '<span class="pill">Silueta</span>',
        unsafe_allow_html=True,
    )
with col_badges:
    st.markdown("<br>", unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# SIN DATOS
# ─────────────────────────────────────────────────────────────────────────────
if uploaded is None:
    st.info(
        "👈 **Carga tu dataset** en la barra lateral para comenzar.\n\n"
        "Acepta `Saber11_Limpio.xlsx` o cualquier CSV exportado en el Taller 1.\n\n"
        "El sistema detectará automáticamente las columnas de puntaje por área."
    )

    # Demo estática con datos sintéticos
    st.markdown("### 👁️ Vista previa con datos de demostración")
    rng = np.random.default_rng(42)
    n_demo = 2000
    demo_areas = ["Matemáticas", "Lectura", "C. Naturales", "Sociales", "Inglés"]
    centers = np.array([[70, 65, 68, 60, 55], [45, 50, 48, 52, 40],
                         [58, 72, 55, 70, 65], [80, 78, 82, 76, 70]])
    demo_labels = rng.integers(0, 4, n_demo)
    demo_X = centers[demo_labels] + rng.normal(0, 8, (n_demo, 5))
    demo_df = pd.DataFrame(demo_X, columns=demo_areas)
    demo_df["Cluster"] = demo_labels.astype(str)

    pca_d = PCA(n_components=2, random_state=42).fit_transform(
        StandardScaler().fit_transform(demo_X)
    )
    fig_demo = px.scatter(
        x=pca_d[:, 0], y=pca_d[:, 1], color=demo_labels.astype(str),
        color_discrete_sequence=COLORS,
        labels={"x": "PC1", "y": "PC2", "color": "Cluster"},
        title="Demo — Clusters en espacio PCA (datos sintéticos)",
        template=PLOTLY_TEMPLATE, opacity=0.7,
    )
    fig_demo.update_traces(marker=dict(size=4))
    fig_demo.update_layout(height=400, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_demo, use_container_width=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# CARGA REAL
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Cargando dataset…"):
    df = load_data(uploaded.read(), uploaded.name)

score_cols = detect_score_cols(df)

if not score_cols:
    st.error("❌ No se detectaron columnas de puntaje. Verifica que el archivo contenga columnas con nombres como `PUNT_MATEMATICAS`, `PUNT_INGLES`, etc.")
    st.stop()

labels_map = {c: short_label(c) for c in score_cols}
len_cols_cache = len(score_cols)  # necesario para reshape en funciones cacheadas

X_raw, X_scaled = prepare_data(df.to_json(), score_cols, max_rows)
X_bytes = X_scaled.astype(np.float64).tobytes()
ncols = X_scaled.shape[1]

# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS DE ENCABEZADO
# ─────────────────────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("📋 Registros", f"{len(X_raw):,}")
m2.metric("📐 Áreas evaluadas", len(score_cols))
m3.metric("🔢 K seleccionado", k_final)
m4.metric("📊 Dataset", uploaded.name[:22] + "…" if len(uploaded.name) > 22 else uploaded.name)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# TABS PRINCIPALES
# ─────────────────────────────────────────────────────────────────────────────
tab_eda, tab_selection, tab_kmeans, tab_aggl, tab_compare, tab_profiles = st.tabs([
    "📊 Exploración",
    "🔍 Selección de K",
    "⚙️ K-Means",
    "🌿 Jerárquico",
    "⚖️ Comparación",
    "🏷️ Perfiles",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.subheader("Distribución de puntajes por área")

    c1, c2 = st.columns(2)

    # Histogramas superpuestos
    fig_hist = go.Figure()
    for col, color in zip(score_cols, COLORS):
        vals = X_raw[col].dropna()
        fig_hist.add_trace(go.Histogram(
            x=vals, name=labels_map[col], opacity=0.65,
            marker_color=color, nbinsx=50,
        ))
    fig_hist.update_layout(
        barmode="overlay", template=PLOTLY_TEMPLATE,
        title="Histogramas de Puntaje por Área",
        xaxis_title="Puntaje", yaxis_title="Frecuencia",
        legend=dict(orientation="h", y=-0.25),
        height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    c1.plotly_chart(fig_hist, use_container_width=True)

    # Violín
    df_melt = X_raw.rename(columns=labels_map).melt(var_name="Área", value_name="Puntaje")
    fig_violin = px.violin(
        df_melt, x="Área", y="Puntaje", color="Área",
        color_discrete_sequence=COLORS, box=True, points=False,
        template=PLOTLY_TEMPLATE, title="Distribución (Violín + Boxplot)",
    )
    fig_violin.update_layout(showlegend=False, height=380,
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    c2.plotly_chart(fig_violin, use_container_width=True)

    # Matriz de correlación
    corr = X_raw.rename(columns=labels_map).corr().round(3)
    fig_corr = px.imshow(
        corr, text_auto=True, color_continuous_scale="Blues",
        title="Matriz de Correlación entre Áreas",
        template=PLOTLY_TEMPLATE, zmin=0, zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_corr, use_container_width=True)

    # Scatter matrix
    with st.expander("🔎 Scatter Matrix (todas las áreas)"):
        fig_scatter = px.scatter_matrix(
            X_raw.rename(columns=labels_map),
            dimensions=list(labels_map.values()),
            color_discrete_sequence=[COLORS[1]],
            opacity=0.3, template=PLOTLY_TEMPLATE,
            title="Scatter Matrix — Puntajes por Área",
        )
        fig_scatter.update_traces(marker=dict(size=2))
        fig_scatter.update_layout(height=600, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_scatter, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SELECCIÓN DE K
# ══════════════════════════════════════════════════════════════════════════════
with tab_selection:
    st.subheader("Selección del número óptimo de clusters")

    with st.spinner("Calculando inercia y silueta para K = {} … {}…".format(k_min, k_max)):
        k_range = list(range(k_min, k_max + 1))
        inertias, silhouettes = [], []
        prog = st.progress(0)
        for i, k in enumerate(k_range):
            km = KMeans(n_clusters=k, init="k-means++", n_init=8, random_state=42, max_iter=300)
            lbs = km.fit_predict(X_scaled)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X_scaled, lbs,
                                                sample_size=min(4000, len(X_scaled)), random_state=42))
            prog.progress((i + 1) / len(k_range))
        prog.empty()

    best_k = k_range[int(np.argmax(silhouettes))]

    col_e, col_s = st.columns(2)

    # Codo
    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(
        x=k_range, y=inertias, mode="lines+markers",
        line=dict(color=COLORS[1], width=2.5),
        marker=dict(size=8, symbol="circle", color=COLORS[1]),
        name="Inercia (WCSS)",
    ))
    fig_elbow.add_vline(x=k_final, line_dash="dash", line_color=COLORS[0],
                        annotation_text=f"K={k_final} seleccionado",
                        annotation_font_color=COLORS[0])
    fig_elbow.update_layout(
        template=PLOTLY_TEMPLATE, title="📐 Método del Codo (Elbow)",
        xaxis_title="K", yaxis_title="Inercia (WCSS)",
        height=370, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    col_e.plotly_chart(fig_elbow, use_container_width=True)

    # Silueta
    bar_colors = [COLORS[0] if k == best_k else COLORS[2] for k in k_range]
    fig_sil = go.Figure()
    fig_sil.add_trace(go.Bar(
        x=k_range, y=silhouettes,
        marker_color=bar_colors,
        text=[f"{s:.3f}" for s in silhouettes],
        textposition="outside",
    ))
    fig_sil.add_vline(x=k_final, line_dash="dash", line_color=COLORS[0])
    fig_sil.update_layout(
        template=PLOTLY_TEMPLATE, title="📏 Coeficiente de Silueta por K",
        xaxis_title="K", yaxis_title="Silueta promedio",
        height=370, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    col_s.plotly_chart(fig_sil, use_container_width=True)

    # Tabla resumen
    st.markdown("#### Tabla de métricas")
    df_metrics = pd.DataFrame({
        "K": k_range,
        "Inercia": [f"{v:,.0f}" for v in inertias],
        "Silueta": [f"{v:.4f}" for v in silhouettes],
        "Recomendado": ["✅" if k == best_k else "" for k in k_range],
    })
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)
    st.info(f"💡 K con mayor coeficiente de silueta: **K = {best_k}** (silueta = {max(silhouettes):.4f}). "
            f"El K final seleccionado en el panel es **{k_final}**.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — K-MEANS
# ══════════════════════════════════════════════════════════════════════════════
with tab_kmeans:
    st.subheader(f"K-Means · K = {k_final}")

    with st.spinner("Entrenando K-Means…"):
        km_labels, km_sil, km_inertia = run_kmeans(X_bytes, k_final, ncols)

    c1, c2 = st.columns(2)
    c1.metric("Silueta", f"{km_sil:.4f}")
    c2.metric("Inercia", f"{km_inertia:,.0f}")

    # PCA para visualización
    with st.spinner("Calculando PCA…"):
        X_pca, var_exp = run_pca(X_bytes, ncols)

    pca_plot_df = pd.DataFrame({
        "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
        "Cluster": km_labels.astype(str),
    })
    if pca_3d and X_pca.shape[1] >= 3:
        pca_plot_df["PC3"] = X_pca[:, 2]

    n_plot = min(8000, len(pca_plot_df))
    idx_plot = np.random.default_rng(42).choice(len(pca_plot_df), n_plot, replace=False)
    plot_sub = pca_plot_df.iloc[idx_plot]

    if pca_3d and "PC3" in pca_plot_df.columns:
        fig_pca = px.scatter_3d(
            plot_sub, x="PC1", y="PC2", z="PC3", color="Cluster",
            color_discrete_sequence=COLORS, opacity=0.6,
            template=PLOTLY_TEMPLATE,
            title=f"K-Means K={k_final} — PCA 3D (var. explicada: {sum(var_exp[:3]):.1%})",
        )
        fig_pca.update_traces(marker=dict(size=2.5))
    else:
        fig_pca = px.scatter(
            plot_sub, x="PC1", y="PC2", color="Cluster",
            color_discrete_sequence=COLORS, opacity=0.6,
            template=PLOTLY_TEMPLATE,
            title=f"K-Means K={k_final} — PCA 2D · {var_exp[0]:.1%}+{var_exp[1]:.1%} var. explicada",
            labels={"PC1": f"PC1 ({var_exp[0]:.1%})", "PC2": f"PC2 ({var_exp[1]:.1%})"},
        )
        fig_pca.update_traces(marker=dict(size=4))

    fig_pca.update_layout(height=480, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_pca, use_container_width=True)

    # Diagrama de silueta por cluster
    with st.expander("📊 Diagrama de Silueta detallado"):
        n_sil = min(4000, len(X_scaled))
        idx_sil = np.random.default_rng(42).choice(len(X_scaled), n_sil, replace=False)
        sil_vals = silhouette_samples(X_scaled[idx_sil], km_labels[idx_sil])

        fig_sil_detail = go.Figure()
        y_lower = 0
        for i in range(k_final):
            vals_i = np.sort(sil_vals[km_labels[idx_sil] == i])
            y_upper = y_lower + len(vals_i)
            fig_sil_detail.add_trace(go.Bar(
                y=list(range(y_lower, y_upper)), x=vals_i,
                orientation="h", name=f"Cluster {i}",
                marker_color=COLORS[i % len(COLORS)],
                showlegend=True,
            ))
            y_lower = y_upper + 20

        fig_sil_detail.add_vline(x=km_sil, line_dash="dash", line_color="white",
                                  annotation_text=f"Media={km_sil:.3f}")
        fig_sil_detail.update_layout(
            template=PLOTLY_TEMPLATE, title="Silueta por muestra — K-Means",
            xaxis_title="Coeficiente de Silueta", yaxis_title="Observaciones",
            height=500, barmode="overlay", bargap=0,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_sil_detail, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — JERÁRQUICO
# ══════════════════════════════════════════════════════════════════════════════
with tab_aggl:
    st.subheader(f"Clustering Jerárquico Ward · K = {k_final}")

    with st.spinner("Entrenando Clustering Jerárquico…"):
        agg_labels, agg_sil = run_agglomerative(X_bytes, k_final, ncols)

    c1, c2 = st.columns(2)
    c1.metric("Silueta", f"{agg_sil:.4f}")
    c2.metric("Método de enlace", "Ward")

    # Dendrograma con matplotlib → imagen embebida
    with st.spinner("Generando dendrograma…"):
        Z = compute_dendrogram(X_bytes, ncols)

    fig_dend, ax_dend = plt.subplots(figsize=(12, 4.5))
    fig_dend.patch.set_facecolor("#0d1117")
    ax_dend.set_facecolor("#161b22")
    dendrogram(
        Z, ax=ax_dend, truncate_mode="lastp", p=28,
        leaf_rotation=45, leaf_font_size=8,
        color_threshold=0.65 * max(Z[:, 2]),
        above_threshold_color="#8b949e",
    )
    ax_dend.set_title("Dendrograma — Ward (muestra 1500 obs.)", color="#e6edf3", fontsize=12, pad=10)
    ax_dend.set_xlabel("Índice de observación", color="#8b949e")
    ax_dend.set_ylabel("Distancia (Ward)", color="#8b949e")
    ax_dend.tick_params(colors="#8b949e")
    for spine in ax_dend.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()

    buf = io.BytesIO()
    fig_dend.savefig(buf, format="png", bbox_inches="tight", facecolor="#0d1117")
    buf.seek(0)
    st.image(buf, use_container_width=True)
    plt.close(fig_dend)

    # PCA scatter jerárquico
    X_pca, var_exp = run_pca(X_bytes, ncols)
    agg_plot_df = pd.DataFrame({
        "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
        "Cluster": agg_labels.astype(str),
    })
    n_plot = min(8000, len(agg_plot_df))
    idx_plot = np.random.default_rng(0).choice(len(agg_plot_df), n_plot, replace=False)
    fig_agg_pca = px.scatter(
        agg_plot_df.iloc[idx_plot], x="PC1", y="PC2", color="Cluster",
        color_discrete_sequence=COLORS, opacity=0.6,
        template=PLOTLY_TEMPLATE,
        title=f"Jerárquico Ward K={k_final} — PCA 2D",
        labels={"PC1": f"PC1 ({var_exp[0]:.1%})", "PC2": f"PC2 ({var_exp[1]:.1%})"},
    )
    fig_agg_pca.update_traces(marker=dict(size=4))
    fig_agg_pca.update_layout(height=430, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_agg_pca, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — COMPARACIÓN
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    st.subheader("Comparación K-Means vs Jerárquico Ward")

    X_pca, var_exp = run_pca(X_bytes, ncols)

    c_left, c_right = st.columns(2)

    for labels, title, col in [
        (km_labels, f"K-Means · Silueta={km_sil:.4f}", c_left),
        (agg_labels, f"Ward · Silueta={agg_sil:.4f}", c_right),
    ]:
        n_plot = min(6000, len(X_pca))
        idx_p = np.random.default_rng(1).choice(len(X_pca), n_plot, replace=False)
        fig_c = px.scatter(
            x=X_pca[idx_p, 0], y=X_pca[idx_p, 1],
            color=labels[idx_p].astype(str),
            color_discrete_sequence=COLORS, opacity=0.65,
            template=PLOTLY_TEMPLATE, title=title,
            labels={"x": f"PC1 ({var_exp[0]:.1%})", "y": f"PC2 ({var_exp[1]:.1%})", "color": "Cluster"},
        )
        fig_c.update_traces(marker=dict(size=4))
        fig_c.update_layout(height=400, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        col.plotly_chart(fig_c, use_container_width=True)

    # Barra comparativa de silueta
    fig_bar = go.Figure(go.Bar(
        x=["K-Means", "Jerárquico Ward"],
        y=[km_sil, agg_sil],
        marker_color=[COLORS[0], COLORS[1]],
        text=[f"{km_sil:.4f}", f"{agg_sil:.4f}"],
        textposition="outside",
        width=0.4,
    ))
    fig_bar.update_layout(
        template=PLOTLY_TEMPLATE, title="Comparación de Coeficiente de Silueta",
        yaxis_title="Silueta", height=340,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, max(km_sil, agg_sil) * 1.25]),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Tabla de resumen
    st.markdown("#### Resumen de métricas")
    df_comp = pd.DataFrame({
        "Algoritmo": ["K-Means", "Jerárquico Ward"],
        "K": [k_final, k_final],
        "Silueta": [round(km_sil, 4), round(agg_sil, 4)],
        "Inercia": [f"{km_inertia:,.0f}", "N/A"],
        "Mejor": ["✅" if km_sil >= agg_sil else "", "✅" if agg_sil > km_sil else ""],
    })
    st.dataframe(df_comp, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — PERFILES
# ══════════════════════════════════════════════════════════════════════════════
with tab_profiles:
    st.subheader("Caracterización de Clusters")

    # Seleccionar qué algoritmo usar para perfiles
    algo_profile = st.radio("Usar etiquetas de:", ["K-Means", "Jerárquico Ward"], horizontal=True)
    profile_labels = km_labels if algo_profile == "K-Means" else agg_labels

    X_raw_idx = X_raw.reset_index(drop=True).copy()
    X_raw_idx["Cluster"] = profile_labels

    cluster_means = X_raw_idx.groupby("Cluster")[score_cols].mean().round(1)
    cluster_means.columns = [labels_map[c] for c in cluster_means.columns]
    cluster_counts = X_raw_idx["Cluster"].value_counts().sort_index()
    cluster_means["N"] = cluster_counts.values
    cluster_means["% Total"] = (cluster_counts.values / len(X_raw_idx) * 100).round(1)

    # Heatmap de perfiles
    hm_vals = cluster_means[[labels_map[c] for c in score_cols]]
    fig_hm = px.imshow(
        hm_vals,
        text_auto=True, color_continuous_scale="YlOrRd",
        template=PLOTLY_TEMPLATE,
        title="Puntaje medio por Área y Cluster",
        labels=dict(x="Área", y="Cluster", color="Puntaje"),
        aspect="auto",
    )
    fig_hm.update_layout(height=max(300, k_final * 55 + 100),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_hm, use_container_width=True)

    # Radar chart interactivo
    st.markdown("#### 🕸️ Radar de Perfiles")
    categories = [labels_map[c] for c in score_cols] + [labels_map[score_cols[0]]]

    fig_radar = go.Figure()
    min_val = hm_vals.min().min()
    max_val = hm_vals.max().max()
    for i, row in hm_vals.iterrows():
        vals = list(row.values) + [row.values[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=categories,
            fill="toself", name=f"Cluster {i}",
            line_color=COLORS[i % len(COLORS)],
            fillcolor=COLORS[i % len(COLORS)],
            opacity=0.35,
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[min_val * 0.85, max_val * 1.05],
                                    color="#8b949e", gridcolor="#30363d"),
                   angularaxis=dict(color="#e6edf3", gridcolor="#30363d"),
                   bgcolor="#161b22"),
        template=PLOTLY_TEMPLATE,
        title="Radar de Puntajes Medios por Cluster",
        height=500, paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.1),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Boxplots por cluster
    st.markdown("#### 📦 Distribución por cluster y área")
    area_sel = st.selectbox("Selecciona área", options=[labels_map[c] for c in score_cols])
    area_col_real = [c for c, v in labels_map.items() if v == area_sel][0]

    box_df = X_raw_idx[[area_col_real, "Cluster"]].copy()
    box_df["Cluster"] = box_df["Cluster"].astype(str)
    fig_box = px.box(
        box_df, x="Cluster", y=area_col_real, color="Cluster",
        color_discrete_sequence=COLORS,
        template=PLOTLY_TEMPLATE,
        title=f"Distribución de {area_sel} por Cluster",
        labels={area_col_real: area_sel},
    )
    fig_box.update_layout(showlegend=False, height=380,
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_box, use_container_width=True)

    # Tabla de perfil
    st.markdown("#### 📋 Tabla de perfiles")
    st.dataframe(cluster_means.style.background_gradient(
        subset=[labels_map[c] for c in score_cols], cmap="YlOrRd"
    ), use_container_width=True)

    # Descarga
    st.markdown("#### 💾 Exportar resultados")
    result_df = X_raw_idx.copy()
    result_df.columns = [labels_map.get(c, c) for c in result_df.columns]
    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar dataset con clusters (.csv)",
        data=csv_bytes,
        file_name="Saber11_Clusters.csv",
        mime="text/csv",
    )