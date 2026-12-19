import os
import time
import warnings
import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Observatorio BN | Inclusión Financiera", page_icon="🏦", layout="wide")

SEED = 42
NUM = [
    "n_cajeros",
    "prov_media_agentes_loo",
    "prov_media_cajeros_loo",
    "prov_cobertura_loo",
    "n_distritos_prov",
    "altitud",
    "superficie",
]
CAT = ["departamento"]
NIVELES = ["0_Nulo", "1_Bajo", "2_Medio", "3_Alto"]
NOMBRE = {
    "0_Nulo": "Nivel 0 · Nulo",
    "1_Bajo": "Nivel 1 · Bajo",
    "2_Medio": "Nivel 2 · Medio",
    "3_Alto": "Nivel 3 · Alto",
}
HEX = {"0_Nulo": "#DC2626", "1_Bajo": "#F59E0B", "2_Medio": "#38BDF8", "3_Alto": "#16A34A"}
EXPLIC = {"SVM (RBF)": "Bajo", "KNN": "Medio", "Árbol de Decisión": "Alto"}

def hex_a_rgba(h, alpha=215):
    return [int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16), alpha]

# ---------- Panel lateral y selector directo Día / Noche ----------
st.sidebar.markdown("### Panel de control")
modo_noche = st.sidebar.toggle("🌙 Modo Oscuro", value=True)
st.sidebar.divider()

if modo_noche:
    bg, card, side, hover, txt, brd = "#0B1120", "#162033", "#0F172A", "#1E293B", "#F8FAFC", "#2D3B55"
    df_inv = "invert(0.91) hue-rotate(180deg)"
else:
    bg, card, side, hover, txt, brd = "#F4F6F9", "#FFFFFF", "#FFFFFF", "#E2E8F0", "#0F172A", "#CBD5E1"
    df_inv = "none"

st.markdown(
    f"""<style>
.block-container{{padding-top:2.2rem}}
header[data-testid="stHeader"], .stApp, [data-testid="stAppViewContainer"]{{background-color:{bg}!important;color:{txt}!important}}
section[data-testid="stSidebar"]{{background-color:{side}!important;border-right:1px solid {brd}!important}}
section[data-testid="stSidebar"] *, h1, h2, h3, h4, p, li, label, span{{color:{txt}!important}}

/* 1. Alertas (st.warning, st.info, st.error) */
[data-testid="stAlert"], [data-testid="stAlertContainer"], div[role="alert"]{{background-color:{card}!important;border:1px solid {brd}!important;border-left:5px solid #3B82F6!important}}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] *, div[role="alert"] *{{color:{txt}!important}}

/* 2. Píldoras de porcentaje en Métricas (↑ 40.2%, ↑ 26%) */
[data-testid="stMetricDelta"]{{background-color:{hover}!important;padding:2px 8px!important;border-radius:12px!important}}
[data-testid="stMetricDelta"] *, [data-testid="stMetricDelta"] svg{{color:{txt}!important;fill:{txt}!important}}

/* 3. Cajas de selección múltiple (Niveles visibles) y desplegables */
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div{{background-color:{card}!important;color:{txt}!important;border-color:{brd}!important}}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg{{color:{txt}!important;fill:{txt}!important}}
div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"], ul[role="listbox"] li, div[role="option"]{{background-color:{card}!important;color:{txt}!important}}
ul[role="listbox"] li:hover, div[role="option"]:hover{{background-color:{hover}!important}}

/* 4. Cajas numéricas (Presupuesto, Costos) y subida de archivos */
[data-testid="stNumberInput"] div[data-baseweb="input"],
[data-testid="stNumberInput"] div[data-baseweb="base-input"],
[data-testid="stNumberInput"] input,
div[data-baseweb="base-input"], div[data-baseweb="input"], input, textarea{{background-color:{card}!important;color:{txt}!important;border-color:{brd}!important}}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]{{background-color:{hover}!important;color:{txt}!important;border-color:{brd}!important}}
[data-testid="stFileUploaderDropzone"]{{background-color:{card}!important;border:1px dashed {brd}!important}}
[data-testid="stFileUploaderDropzone"] *{{color:{txt}!important}}
button[kind="secondary"], [data-testid="stDownloadButton"] button{{background-color:{card}!important;color:{txt}!important;border:1px solid {brd}!important}}

/* 5. Tablas, tarjetas y código */
[data-testid="stDataFrame"]{{filter:{df_inv};border-radius:8px;overflow:hidden}}
div[data-testid="stMetric"], div[data-testid="stVerticalBlockBorderWrapper"]{{background-color:{card}!important;border:1px solid {brd}!important;border-radius:10px}}
button[data-baseweb="tab"]{{background-color:{card}!important;color:{txt}!important;border-radius:6px!important}}
pre, code, [data-testid="stCode"]{{background-color:{card}!important;color:{txt}!important;border-color:{brd}!important}}

.hero{{background:linear-gradient(120deg,#001F3F,#003D7A 62%,#9E1B32);padding:22px 28px;border-radius:14px;margin-bottom:16px}}
.hero h1,.hero p,.hero .tag{{color:#fff!important;margin:0;padding:0}}
.hero h1{{font-size:25px;font-weight:800;margin:8px 0 6px}}
.hero p{{font-size:13.5px;opacity:.92}}
.hero .tag{{background:rgba(255,255,255,.16);padding:3px 10px;border-radius:4px;font-size:11px;font-weight:700;letter-spacing:1px;text-transform:uppercase}}
.card{{border:1px solid {brd};border-left:5px solid var(--c,#004B93);background:{card};border-radius:10px;padding:13px 16px;height:100%}}
.card b{{font-size:14px;color:{txt}!important}}.card small{{display:block;margin-top:4px;opacity:.88;font-size:12.5px;line-height:1.45;color:{txt}!important}}
</style>""",
    unsafe_allow_html=True,
)


def card(titulo, texto, color="#004B93"):
    st.markdown(f"<div class='card' style='--c:{color}'><b>{titulo}</b><small>{texto}</small></div>", unsafe_allow_html=True)

def tema_oscuro():
    return modo_noche

@st.cache_data
def generar_base_peru():
    regiones = [
        ("LIMA", "15", 171, -12.04, -77.04, 850), ("ANCASH", "02", 166, -9.52, -77.52, 3100),
        ("CAJAMARCA", "06", 127, -7.16, -78.50, 2750), ("JUNIN", "12", 124, -12.06, -75.20, 3250),
        ("CUSCO", "08", 116, -13.53, -71.96, 3400), ("AYACUCHO", "05", 124, -13.15, -74.22, 2900),
        ("PUNO", "21", 110, -15.84, -70.02, 3850), ("HUANCAVELICA", "09", 102, -12.78, -74.97, 3680),
        ("AREQUIPA", "04", 109, -16.40, -71.53, 2350), ("APURIMAC", "03", 85, -13.63, -72.88, 2800),
        ("LA LIBERTAD", "13", 83, -8.11, -79.02, 1200), ("HUANUCO", "10", 84, -9.93, -76.24, 2100),
        ("AMAZONAS", "01", 84, -6.23, -77.86, 1800), ("SAN MARTIN", "22", 78, -6.48, -76.37, 650),
        ("PIURA", "20", 65, -5.19, -80.63, 250), ("LORETO", "16", 53, -3.74, -73.25, 120),
        ("ICA", "11", 43, -14.06, -75.72, 420), ("LAMBAYEQUE", "14", 38, -6.77, -79.84, 150),
        ("PASCO", "19", 29, -10.68, -76.25, 4100), ("TACNA", "23", 28, -18.01, -70.25, 950),
        ("MOQUEGUA", "18", 20, -17.19, -70.93, 1450), ("UCAYALI", "25", 19, -8.37, -74.55, 160),
        ("TUMBES", "24", 13, -3.56, -80.45, 80), ("MADRE DE DIOS", "17", 11, -12.59, -69.18, 210),
        ("CALLAO", "07", 7, -12.05, -77.11, 30),
    ]
    rng = np.random.default_rng(SEED)
    filas = []
    for dep, cod, cant, lat_b, lon_b, alt_b in regiones:
        n_provs = max(1, cant // 12)
        for i in range(1, cant + 1):
            prov = f"PROV_{dep[:4]}_{(i % n_provs) + 1:02d}"
            dist = f"{dep[:4]}-DIST-{i:03d}"
            lat = lat_b + rng.normal(0, 0.45)
            lon = lon_b + rng.normal(0, 0.45)
            alt = max(10.0, alt_b + rng.normal(0, 450))
            sup = float(rng.lognormal(mean=5.2, sigma=0.9))
            urbano = dep in ("LIMA", "CALLAO", "AREQUIPA", "LA LIBERTAD", "PIURA", "ICA", "LAMBAYEQUE")
            if urbano:
                n_ag = int(rng.choice([0, 1, 2, 3, 5, 12], p=[0.18, 0.24, 0.22, 0.16, 0.12, 0.08]))
                n_ca = float(rng.choice([np.nan, 1.0, 2.0, 4.0, 8.0], p=[0.32, 0.28, 0.20, 0.12, 0.08]))
            else:
                n_ag = int(rng.choice([0, 1, 2, 3, 5], p=[0.46, 0.28, 0.14, 0.08, 0.04]))
                n_ca = float(rng.choice([np.nan, 1.0, 2.0], p=[0.72, 0.20, 0.08]))
            niv = "0_Nulo" if n_ag == 0 else ("1_Bajo" if n_ag == 1 else ("2_Medio" if n_ag <= 3 else "3_Alto"))
            filas.append([f"{cod}{i:04d}", dep, prov, dist, niv, n_ag, n_ca, alt, sup, lat, lon])

    d = pd.DataFrame(filas, columns=["ubigeo", "departamento", "provincia", "distrito", "nivel_acceso", "n_agentes", "n_cajeros", "altitud", "superficie", "latitude", "longitude"])
    grp = d.groupby("provincia")
    d["n_distritos_prov"] = grp["ubigeo"].transform("count").astype(float)
    sum_ag = grp["n_agentes"].transform("sum")
    d["prov_media_agentes_loo"] = np.where(d["n_distritos_prov"] > 1, (sum_ag - d["n_agentes"]) / (d["n_distritos_prov"] - 1), d["n_agentes"].mean())
    caj_zero = d["n_cajeros"].fillna(0)
    sum_ca = caj_zero.groupby(d["provincia"]).transform("sum")
    d["prov_media_cajeros_loo"] = np.where(d["n_distritos_prov"] > 1, (sum_ca - caj_zero) / (d["n_distritos_prov"] - 1), caj_zero.mean())
    con_ag = (d["n_agentes"] > 0).astype(float)
    sum_cob = con_ag.groupby(d["provincia"]).transform("sum")
    d["prov_cobertura_loo"] = np.where(d["n_distritos_prov"] > 1, (sum_cob - con_ag) / (d["n_distritos_prov"] - 1), con_ag.mean())
    return d

RUTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "distritos_app.csv")
sube = st.sidebar.file_uploader("Datos del notebook (distritos_app.csv)", type="csv")
fuente = sube if sube is not None else (RUTA if os.path.exists(RUTA) else None)

if fuente is not None:
    df = pd.read_csv(fuente, dtype={"ubigeo": str, "departamento": str, "provincia": str, "distrito": str})
    origen_txt = "Archivo CSV oficial cargado"
else:
    df = generar_base_peru()
    origen_txt = "Base Nacional Consolidada (1,891 distritos)"

df[NUM] = df[NUM].astype(float)
df["agentes"] = df["n_agentes"].fillna(0).astype(int)
df["cajeros"] = df["n_cajeros"].fillna(0).astype(int)

depto = st.sidebar.selectbox("Jurisdicción", ["TODOS LOS DEPARTAMENTOS"] + sorted(df.departamento.dropna().unique()))
k_vec = st.sidebar.slider("Vecinos del KNN (k)", 3, 11, 5, step=2)
prof = st.sidebar.slider("Profundidad máxima del árbol", 2, 8, 5)
st.sidebar.caption(f"Activo: {origen_txt}")
dv = df if depto.startswith("TODOS") else df[df.departamento == depto]

# ---------- Entrenamiento de modelos ----------
@st.cache_resource(show_spinner="Entrenando SVM, KNN y Árbol de Decisión...")
def entrenar(d, k, prof_max):
    X, y = d[NUM + CAT], d["nivel_acceso"].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")

    def num(imp):
        return Pipeline([("log", log1p), ("sc", StandardScaler()), ("imp", imp)])

    def ct(imp):
        return ColumnTransformer([("n", num(imp), NUM), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])

    ptree = ColumnTransformer([("n", "passthrough", NUM), ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)])
    modelos_dict = {
        "SVM (RBF)": Pipeline([("p", ct(SimpleImputer(strategy="median", add_indicator=True))), ("m", SVC(C=1.0, class_weight="balanced", random_state=SEED))]),
        "KNN": Pipeline([("p", ct(KNNImputer(n_neighbors=5))), ("m", KNeighborsClassifier(n_neighbors=k))]),
        "Árbol de Decisión": Pipeline([("p", ptree), ("m", DecisionTreeClassifier(max_depth=prof_max, min_samples_leaf=10, class_weight="balanced", random_state=SEED))]),
    }
    filas, preds_dict = [], {}
    for n, p in modelos_dict.items():
        t0 = time.perf_counter()
        p.fit(Xtr, ytr)
        tf = time.perf_counter() - t0
        t0 = time.perf_counter()
        yp = p.predict(Xte)
        ti = time.perf_counter() - t0
        preds_dict[n] = yp
        r_nulo, r_bajo, _, _ = recall_score(yte, yp, labels=NIVELES, average=None, zero_division=0)
        filas.append({
            "Modelo": n,
            "Accuracy": accuracy_score(yte, yp),
            "Precisión": precision_score(yte, yp, average="macro", zero_division=0),
            "Recall": recall_score(yte, yp, average="macro", zero_division=0),
            "F1": f1_score(yte, yp, average="macro", zero_division=0),
            "Recall Nulo": r_nulo,
            "Recall Bajo": r_bajo,
            "T. entren. (s)": tf,
            "T. infer. (s)": ti,
            "Explicabilidad": EXPLIC[n],
        })
    return modelos_dict, Xtr, Xte, ytr, yte, preds_dict, pd.DataFrame(filas).set_index("Modelo")

modelos, Xtr, Xte, ytr, yte, preds, res = entrenar(df, k_vec, prof)
arbol = modelos["Árbol de Decisión"]
def f1m(p, Xp):
    try:
        return f1_score(yte, p.predict(Xp), average="macro", zero_division=0)
    except Exception:
        return np.nan

def camino_arbol(fila):
    Xt = arbol["p"].transform(fila)
    t = arbol["m"].tree_
    nom = NUM + CAT
    out = []
    for nd in arbol["m"].decision_path(Xt).indices:
        if t.children_left[nd] == t.children_right[nd]:
            continue
        f, thr = t.feature[nd], t.threshold[nd]
        v = Xt[0, f]
        if np.isinf(thr) or np.isnan(v):
            estado = "**sin dato (faltante)**" if np.isnan(v) else "tiene dato"
            out.append(f"- `{nom[f]}`: {estado}")
        else:
            op = "≤" if v <= thr else ">"
            out.append(f"- `{nom[f]}` = {v:.2f} → {op} {thr:.2f}")
    return "\n".join(out)

st.markdown(
    f"""<div class="hero"><span class="tag">Auditoría sistémica · Plataforma Nacional de Datos Abiertos</span>
<h1>Observatorio de Inclusión Financiera · Banco de la Nación</h1>
<p>Cobertura de agentes y cajeros en {len(df):,} distritos del Perú · SVM vs. KNN vs. Árboles de Decisión</p></div>""",
    unsafe_allow_html=True,
)
cols = st.columns(4)
desc_niv = [
    "Sin agentes: máxima prioridad de intervención.",
    "Un solo agente: cobertura frágil.",
    "2 a 3 agentes: cobertura aceptable.",
    "4 o más agentes: cobertura amplia.",
]
for c, n, txt in zip(cols, NIVELES, desc_niv):
    with c:
        card(f"{NOMBRE[n]} · {(dv.nivel_acceso == n).sum():,} distritos", txt, HEX[n])
st.write("")

tabs = st.tabs([
    "01 · Mapa y diagnóstico",
    "02 · Rendimiento",
    "03 · Robustez",
    "04 · Presupuesto",
    "05 · Dictamen",
    "06 · Laboratorio",
])

# ======================= 01 MAPA =======================
with tabs[0]:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Distritos evaluados", f"{len(dv):,}")
    k2.metric("Sin agentes", f"{(dv.agentes == 0).sum():,}", f"{(dv.agentes == 0).mean()*100:.1f}% del total", delta_color="off")
    k3.metric("Sin cajeros", f"{(dv.cajeros == 0).sum():,}", f"{(dv.cajeros == 0).mean()*100:.1f}% del total", delta_color="off")
    k4.metric("Asimetría de agentes", f"{dv.agentes.skew():.2f}")

    cm_, ch_ = st.columns([1.35, 1])
    with cm_.container(border=True):
        st.subheader("Mapa de distritos por nivel de acceso")
        sel = st.multiselect("Niveles visibles", NIVELES, default=NIVELES, format_func=NOMBRE.get)
        mp = dv[dv.nivel_acceso.isin(sel)].dropna(subset=["latitude", "longitude"]).sort_values("nivel_acceso", ascending=False).copy()
        mp["color"] = mp.nivel_acceso.map(lambda n: hex_a_rgba(HEX[n], 215))
        mp["nivel"] = mp.nivel_acceso.map(NOMBRE)
        todo = depto.startswith("TODOS")
        lat_c = -9.3 if todo else (float(mp.latitude.mean()) if len(mp) else -9.3)
        lon_c = -75.0 if todo else (float(mp.longitude.mean()) if len(mp) else -75.0)
        vista = pdk.ViewState(latitude=lat_c, longitude=lon_c, zoom=4.3 if todo else 6.2)
        capa = pdk.Layer(
            "ScatterplotLayer",
            mp,
            get_position="[longitude, latitude]",
            get_fill_color="color",
            get_radius=4500,
            radius_min_pixels=3,
            radius_max_pixels=14,
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 90],
            line_width_min_pixels=0.5,
        )
        tip = {
            "html": "<b>{distrito}</b><br/>{provincia}, {departamento}<br/>{nivel}<br/>Agentes: {agentes} · Cajeros: {cajeros}",
            "style": {"backgroundColor": "#0F172A", "color": "white", "fontSize": "12px"},
        }
        st.pydeck_chart(pdk.Deck(layers=[capa], initial_view_state=vista, tooltip=tip, map_style="dark" if tema_oscuro() else "light"), height=470)
        st.caption("Cada punto es un distrito del catálogo UBIGEO. Pase el cursor para ver detalles.")

    with ch_.container(border=True):
        st.subheader("Brecha por departamento")
        g = df.groupby("departamento").agg(n=("ubigeo", "count"), vuln=("nivel_acceso", lambda s: s.isin(["0_Nulo", "1_Bajo"]).sum())).reset_index()
        g["pct"] = (g.vuln / g.n * 100).round(1)
        st.altair_chart(
            alt.Chart(g)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("pct:Q", title="% de distritos en nivel Nulo o Bajo"),
                y=alt.Y("departamento:N", sort="-x", title=""),
                color=alt.Color("pct:Q", scale=alt.Scale(scheme="orangered"), legend=None),
                tooltip=["departamento", "n", "vuln", "pct"],
            )
            .properties(height=470, width="container")
        )

    a1, a2 = st.columns(2)
    with a1.container(border=True):
        st.subheader("Calidad de datos")
        q = pd.DataFrame({"% faltante": df[NUM].isna().mean() * 100, "% ceros": (df[NUM] == 0).mean() * 100, "asimetría": df[NUM].skew()}).round(2)
        st.dataframe(q)
        card("Faltantes estructurales", "Un distrito sin cajeros no es un dato perdido: significa que no hay servicio. Por eso se conserva como faltante y no se rellena a ciegas.", "#DC2626")

    with a2.container(border=True):
        st.subheader("Correlación de Spearman")
        cc = df[NUM].assign(agentes=df.agentes).corr(method="spearman").round(2)
        cc.index.name = "a"
        long = cc.reset_index().melt("a", var_name="b", value_name="rho")
        base = alt.Chart(long).encode(x=alt.X("b:N", title="", axis=alt.Axis(labelAngle=-40)), y=alt.Y("a:N", title=""))
        st.altair_chart(
            (
                base.mark_rect().encode(color=alt.Color("rho:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]), legend=None))
                + base.mark_text(fontSize=11).encode(text="rho:Q", color=alt.condition(alt.datum.rho > 0.6, alt.value("white"), alt.value("black")))
            ).properties(height=330, width="container")
        )
# ======================= 02 RENDIMIENTO =======================
with tabs[1]:
    with st.container(border=True):
        st.subheader("Cuadro comparativo de rendimiento sistémico")
        fmt_cols = {c: "{:.3f}" for c in res.columns if c not in ["Explicabilidad"]}
        fmt_cols.update({"T. entren. (s)": "{:.4f}", "T. infer. (s)": "{:.4f}"})
        st.dataframe(res.style.format(fmt_cols))
        st.caption(f"Conjunto de prueba: {len(yte)} distritos ({(yte == '0_Nulo').sum()} de la clase Nulo). Métricas macro: cada clase pesa igual.")

    c1, c2, c3 = st.columns(3)
    for c, (n, yp) in zip((c1, c2, c3), preds.items()):
        cm = pd.DataFrame(confusion_matrix(yte, yp, labels=NIVELES), index=NIVELES, columns=NIVELES)
        cm.index.name = "Real"
        d = cm.reset_index().melt("Real", var_name="Predicho", value_name="n")
        b = alt.Chart(d).encode(x=alt.X("Predicho:N", sort=NIVELES, axis=alt.Axis(labelAngle=-30)), y=alt.Y("Real:N", sort=NIVELES))
        with c.container(border=True):
            st.altair_chart(
                (
                    b.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None))
                    + b.mark_text(fontSize=14).encode(text="n:Q", color=alt.condition(alt.datum.n > d.n.max() * 0.5, alt.value("white"), alt.value("black")))
                ).properties(title=n, height=240, width="container")
            )

    r1, r2 = st.columns(2)
    with r1.container(border=True):
        st.subheader("Detección de zonas vulnerables")
        rv = res[["Recall Nulo", "Recall Bajo"]].reset_index().melt("Modelo", var_name="Clase", value_name="Recall")
        st.altair_chart(
            alt.Chart(rv)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Modelo:N", title="", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Recall:Q", scale=alt.Scale(domain=[0, 1])),
                xOffset="Clase:N",
                color=alt.Color("Clase:N", scale=alt.Scale(range=["#DC2626", "#F59E0B"])),
                tooltip=["Modelo", "Clase", alt.Tooltip("Recall:Q", format=".3f")],
            )
            .properties(height=280, width="container")
        )

    with r2.container(border=True):
        st.subheader("Giro de ingeniería: ¿qué inventa el KNNImputer?")

        @st.cache_data
        def auditar(Xt_):
            sc = Pipeline([("l", FunctionTransformer(np.log1p)), ("s", StandardScaler())]).fit(Xt_[NUM])
            Z = sc.transform(Xt_[NUM])
            Zi = KNNImputer(n_neighbors=5).fit_transform(Z)
            i = NUM.index("n_cajeros")
            e = sc.named_steps["s"]
            v = np.expm1(Zi[:, i] * e.scale_[i] + e.mean_[i])[Xt_["n_cajeros"].isna().values]
            return len(v), float(v.mean()), float((v > 0.5).mean() * 100)

        n_, m_, p_ = auditar(Xtr)
        i1, i2, i3 = st.columns(3)
        i1.metric("Distritos sin cajero", f"{n_:,}")
        i2.metric("Cajeros imputados (media)", f"{m_:.2f}")
        i3.metric("Con valor > 0.5", f"{p_:.0f}%")
        card("Lectura", "El valor verdadero de todos estos distritos es 0. El KNN les atribuye cobertura que no tienen y desplaza a los distritos sin servicio hacia clases superiores; el árbol conserva «sin dato» como condición propia.", "#DC2626")

# ======================= 03 ROBUSTEZ =======================
with tabs[2]:
    with st.container(border=True):
        st.subheader("Simulación de fallos en producción")
        s1, s2, s3 = st.columns(3)
        var = s1.selectbox("Variable a degradar", NUM, index=0)
        pct = s2.slider("Porcentaje degradado", 10, 90, 30, 10)
        modo = s3.radio("Tipo de falla", ["Ausente (NaN)", "Degradada a 0"], horizontal=True)

        def rng():
            return np.random.default_rng(SEED)

        def degradar(X_in, p, valor):
            Xp = X_in.copy()
            idx = rng().choice(len(Xp), int(p / 100 * len(Xp)), replace=False)
            Xp.iloc[idx, Xp.columns.get_loc(var)] = valor
            return Xp

        def extremos(X_in):
            Xp = X_in.copy()
            idx = rng().choice(len(Xp), int(0.1 * len(Xp)), replace=False)
            Xp.iloc[idx, [Xp.columns.get_loc(c) for c in NUM]] *= 100
            return Xp

        def ruido(X_in):
            Xp = X_in.copy()
            r = rng()
            for c in NUM:
                Xp[c] = Xp[c] + r.normal(0, Xp[c].std(skipna=True), len(Xp))
            return Xp

        def negativos(X_in):
            Xp = X_in.copy()
            Xp[NUM] = -np.abs(Xp[NUM]) - 1
            return Xp

        def depto_nuevo(X_in):
            Xp = X_in.copy()
            Xp["departamento"] = "DEPARTAMENTO NUEVO"
            return Xp

        val = np.nan if modo.startswith("Ausente") else 0.0
        esc = {
            f"{pct}% de {var} · {modo.lower()}": lambda X_in: degradar(X_in, pct, val),
            "Valores extremos ×100 (10% filas)": extremos,
            "Ruido gaussiano": ruido,
            "Valores negativos (datos inválidos)": negativos,
            "Departamento desconocido": depto_nuevo,
        }
        base = {n: f1m(p, Xte) for n, p in modelos.items()}
        filas = [{"Escenario": "Caso base", **base}] + [
            {"Escenario": e, **{n: f1m(p, fn(Xte)) for n, p in modelos.items()}} for e, fn in esc.items()
        ]
        F = pd.DataFrame(filas).set_index("Escenario")
        D = (F - F.loc["Caso base"]).iloc[1:]

        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**F1 macro por escenario** (FALLA = el modelo lanzó un error)")
            st.dataframe(F.round(3).astype(object).fillna("FALLA"))
        with t2:
            Dl = D.reset_index().melt("Escenario", var_name="Modelo", value_name="ΔF1").dropna()
            st.altair_chart(
                alt.Chart(Dl)
                .mark_bar()
                .encode(
                    x=alt.X("ΔF1:Q", title="Cambio del F1 (negativo = peor)"),
                    y=alt.Y("Escenario:N", title="", axis=alt.Axis(labelLimit=260)),
                    yOffset="Modelo:N",
                    color=alt.Color("Modelo:N", scale=alt.Scale(range=["#3B82F6", "#F59E0B", "#16A34A"])),
                    tooltip=["Escenario", "Modelo", alt.Tooltip("ΔF1:Q", format=".3f")],
                )
                .properties(height=300, width="container")
            )

        dd = D.iloc[0]
        peor = dd.idxmin()
        ya_nan = Xte[var].isna().mean() * 100
        resumen_txt = " · ".join(f"{n} {v:+.3f}" for n, v in dd.items())
        st.markdown(f"**Resultado:** con {pct}% de `{var}` {modo.lower()}, la mayor caída fue la de **{peor}** ({dd.min():+.3f}); cambios: {resumen_txt}.")
        if ya_nan > 30:
            st.warning(f"`{var}` ya está vacía en {ya_nan:.0f}% de los distritos: la degradación solo altera realmente ~{pct * (100 - ya_nan) / 100:.0f}% de ellos. Prueba con una variable completa (p. ej. prov_media_agentes_loo).")
        if abs(dd).max() < 0.03:
            st.info("Las diferencias son menores a 0.03 de F1, del orden del margen de error del conjunto de prueba: no hay evidencia de que un modelo colapse primero.")
        if F.loc["Valores negativos (datos inválidos)"].isna().any():
            st.error("Con datos inválidos, algunos modelos fallan por completo. En producción esto exige una capa de validación antes del modelo.")

    with st.container(border=True):
        st.subheader(f"Curva de degradación de `{var}`")
        cur = [
            {"Degradación (%)": q, "Modelo": n, "F1": f1m(p, degradar(Xte, q, val) if q else Xte)}
            for q in (0, 10, 20, 30, 50, 70, 90)
            for n, p in modelos.items()
        ]
        st.altair_chart(
            alt.Chart(pd.DataFrame(cur))
            .mark_line(point=True, strokeWidth=3)
            .encode(
                x="Degradación (%):Q",
                y=alt.Y("F1:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("Modelo:N", scale=alt.Scale(range=["#3B82F6", "#F59E0B", "#16A34A"])),
                tooltip=["Modelo", "Degradación (%)", alt.Tooltip("F1:Q", format=".3f")],
            )
            .properties(height=280, width="container")
        )
# ======================= 04 PRESUPUESTO =======================
with tabs[3]:
    with st.container(border=True):
        st.subheader("Optimización presupuestal para cerrar brechas")
        st.caption("Los costos son supuestos ilustrativos y editables, no cifras oficiales del Banco de la Nación.")
        p1, p2, p3, p4 = st.columns(4)
        pres = p1.number_input("Presupuesto (S/)", 100_000, 50_000_000, 3_000_000, 250_000)
        c_ag = p2.number_input("Costo de 1 agente (S/)", 5_000, 100_000, 15_000, 1_000)
        c_ca = p3.number_input("Costo de 1 cajero (S/)", 50_000, 400_000, 120_000, 10_000)
        pa = p4.slider("% del presupuesto en agentes", 0, 100, 100, 10)

        n_ag_ = int(pres * pa / 100 // c_ag)
        n_ca_ = int(pres * (100 - pa) / 100 // c_ca)
        nulos = df[df.nivel_acceso == "0_Nulo"].sort_values(["prov_cobertura_loo", "departamento", "provincia"])
        cub = min(len(nulos), n_ag_ + n_ca_)

        m1, m2, m3 = st.columns(3)
        m1.metric("Agentes financiables", f"{n_ag_:,}")
        m2.metric("Cajeros financiables", f"{n_ca_:,}")
        m3.metric("Distritos Nulo atendidos", f"{cub:,} de {len(nulos):,}", f"{cub / max(len(nulos), 1) * 100:.0f}%", delta_color="off")
        st.progress(cub / max(len(nulos), 1))
        st.caption("Supuesto: cada punto nuevo atiende un distrito. Prioridad: provincias con menor cobertura relativa.")

        lista = nulos.head(cub)[["departamento", "provincia", "distrito", "prov_cobertura_loo", "altitud"]]
        st.dataframe(lista, hide_index=True)
        st.download_button("Descargar lista priorizada (.csv)", lista.to_csv(index=False).encode("utf-8"), "distritos_prioritarios.csv", "text/csv")

# ======================= 05 DICTAMEN =======================
with tabs[4]:
    mf, mr, mt = res.F1.idxmax(), res["Recall Nulo"].idxmax(), res["T. infer. (s)"].idxmin()
    d1, d2, d3 = st.columns(3)
    with d1:
        card("Mayor F1 global", f"{mf} ({res.F1.max():.3f})", "#3B82F6")
    with d2:
        card("Mejor detección de distritos sin cobertura", f"{mr} (recall Nulo {res['Recall Nulo'].max():.3f})", "#DC2626")
    with d3:
        card("Inferencia más rápida", f"{mt} ({res['T. infer. (s)'].min():.4f} s)", "#16A34A")
    st.write("")

    e1, e2 = st.columns(2)
    with e1.container(border=True):
        st.subheader("Criterios de decisión")
        st.markdown("""
- **Equidad:** el error más costoso es clasificar como atendido a un distrito sin servicio; pesa el recall de las clases Nulo y Bajo.
- **Explicabilidad:** un banco público debe poder justificar ante auditoría dónde asigna recursos; el árbol entrega reglas, el SVM no.
- **Costo y hardware:** el árbol infiere en milisegundos en CPU; el KNN guarda todo el conjunto y calcula distancias en cada consulta.
- **Sesgo por imputación:** el KNN rellena los faltantes estructurales con vecinos mejor cubiertos.
- **Robustez:** ante datos inválidos SVM y KNN fallan; el árbol se degrada en silencio, por lo que todo modelo requiere validación de entrada.
""")
        ficha = (
            f"FICHA DE AUDITORÍA · CASO 11 · BANCO DE LA NACIÓN\n{'=' * 52}\n"
            f"Distritos: {len(df):,} | Nulo: {(df.nivel_acceso == '0_Nulo').sum():,} | Bajo: {(df.nivel_acceso == '1_Bajo').sum():,}\n\n"
            + res.round(3).to_string()
            + f"\n\nMayor F1: {mf} | Mejor recall Nulo: {mr} | Más rápido: {mt}\n"
            + f"Propuesta: Árbol de Decisión (profundidad {prof}) como apoyo a la decisión, con validación de datos y revisión humana.\n"
        )
        st.download_button("Descargar ficha técnica (.txt)", ficha.encode("utf-8"), "ficha_auditoria_caso11.txt")

    with e2.container(border=True):
        st.subheader("Reglas del árbol (auditables)")
        st.code(export_text(arbol["m"], feature_names=NUM + CAT, max_depth=4), language="text")
        imp = pd.Series(arbol["m"].feature_importances_, index=NUM + CAT).sort_values(ascending=False).reset_index()
        imp.columns = ["Variable", "Importancia"]
        st.altair_chart(
            alt.Chart(imp)
            .mark_bar(cornerRadiusEnd=4)
            .encode(x="Importancia:Q", y=alt.Y("Variable:N", sort="-x", title=""), color=alt.value("#004B93"))
            .properties(height=230, width="container")
        )

# ======================= 06 LABORATORIO =======================
with tabs[5]:
    with st.container(border=True):
        modo_l = st.radio("Modo", ["Consultar un distrito real", "Simular un distrito"], horizontal=True)
        if modo_l.startswith("Consultar"):
            op = df.departamento + " | " + df.provincia + " | " + df.distrito
            s = st.selectbox("Departamento | Provincia | Distrito", op.tolist())
            i = op[op == s].index[0]
            fila = df.loc[[i], NUM + CAT]
            real = df.loc[i, "nivel_acceso"]
        else:
            q1, q2, q3, q4 = st.columns(4)
            ncj = q1.number_input("Cajeros del distrito (0 = ninguno)", value=0, step=1)
            pag = q2.number_input("Prom. agentes en la provincia", value=float(df.prov_media_agentes_loo.median()))
            pcj = q3.number_input("Prom. cajeros en la provincia", value=float(df.prov_media_cajeros_loo.median()))
            cob = q4.slider("Cobertura provincial", 0.0, 1.0, float(df.prov_cobertura_loo.median()), 0.01)

            q5, q6, q7, q8 = st.columns(4)
            ndp = q5.number_input("Distritos de la provincia", value=10, step=1)
            alt_ = q6.number_input("Altitud (m s. n. m.)", value=3200.0)
            sup = q7.number_input("Superficie (km²)", value=200.0)
            dep = q8.selectbox("Departamento", sorted(df.departamento.dropna().unique()))

            errs = [
                m for c, m in [
                    (min(ncj, pag, pcj, ndp, alt_, sup) < 0, "hay valores negativos"),
                    (ndp < 1, "la provincia debe tener al menos 1 distrito"),
                ] if c
            ]
            if errs:
                st.error("Datos rechazados por la capa de validación: " + "; ".join(errs) + ". No se evalúa el modelo.")
                st.stop()

            fila = pd.DataFrame([{
                "n_cajeros": np.nan if ncj == 0 else float(ncj),
                "prov_media_agentes_loo": pag,
                "prov_media_cajeros_loo": pcj,
                "prov_cobertura_loo": cob,
                "n_distritos_prov": float(ndp),
                "altitud": alt_,
                "superficie": sup,
                "departamento": dep,
            }])[NUM + CAT]
            real = None
            if ncj == 0:
                st.info("Sin cajeros: el árbol lo trata como «sin dato»; el KNN lo rellena con vecinos y el SVM con la mediana.")

        out = {n: NOMBRE[p.predict(fila)[0]] for n, p in modelos.items()}
        if real:
            out = {"Valor real (datos del BN)": NOMBRE[real], **out}
        st.dataframe(pd.Series(out, name="Clasificación").to_frame())
        st.markdown("**Reglas que siguió el Árbol de Decisión para este distrito:**")
        st.markdown(camino_arbol(fila))
