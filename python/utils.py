from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
RUTA_DATOS = RAIZ / "data" / "banco_limpio.csv"

# Códigos hexadecimales para series y clases del objetivo (turquesa = Sí, pizarra = No)
C_PRIM = "#2DD4BF"
C_SEC = "#F59E0B"
C_TER = "#818CF8"
C_ROSA = "#F472B6"
C_AZUL = "#38BDF8"
C_GRIS = "#475569"
PALETA = [C_PRIM, C_SEC, C_TER, C_ROSA, C_AZUL, "#A3E635", "#FB7185", "#FCD34D"]
COLOR_Y = {"Sí": C_PRIM, "No": C_GRIS}

# Secuencias ordenadas para ejes categóricos ordinales y temporales
ORDEN_MES = ["Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
ORDEN_DIA = ["Lun", "Mar", "Mié", "Jue", "Vie"]
ORDEN_EDAD = ["17-25", "26-35", "36-45", "46-55", "56-65", "66+"]
ORDEN_EDU = [
    "Sin estudios", "Básica 4 años", "Básica 6 años", "Básica 9 años",
    "Secundaria", "Técnica/Profesional", "Universitaria", "Desconocido",
]

# Registra y activa una plantilla Plotly oscura con fondo transparente y rejilla tenue
pio.templates["banco"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Segoe UI, sans-serif", color="#CBD5E1", size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETA,
        title=dict(font=dict(size=16, color="#E5ECF6"), x=0.01),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)", linecolor="rgba(148,163,184,0.25)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)", linecolor="rgba(148,163,184,0.25)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.08, x=0),
        hoverlabel=dict(bgcolor="#111B2E", bordercolor="#2DD4BF", font=dict(color="#E5ECF6")),
        margin=dict(l=10, r=10, t=50, b=10),
    )
)
pio.templates.default = "plotly_dark+banco"


@st.cache_data(show_spinner="Cargando datos del banco...")
def cargar_datos() -> pd.DataFrame:
    # Lee el CSV limpio en UTF-8 y añade la etiqueta textual Sí/No para leyendas de gráficos
    df = pd.read_csv(RUTA_DATOS, encoding="utf-8")
    df["suscribio_txt"] = df["suscribio"].map({1: "Sí", 0: "No"})
    return df


def datos_filtrados() -> pd.DataFrame:
    # Recupera el subconjunto filtrado en la barra lateral desde el estado de sesión
    return st.session_state.get("df_filtrado", cargar_datos())


# Metadatos descriptivos de cada variable para la tabla de consulta inicial
DICCIONARIO = pd.DataFrame([
    ("edad", "Edad del cliente (años)", "Cliente", "Numérica"),
    ("trabajo", "Tipo de empleo", "Cliente", "Categórica"),
    ("estado_civil", "Estado civil", "Cliente", "Categórica"),
    ("educacion", "Nivel educativo", "Cliente", "Categórica"),
    ("mora_credito", "¿Tiene créditos en mora?", "Cliente", "Categórica"),
    ("hipoteca", "¿Tiene préstamo hipotecario?", "Cliente", "Categórica"),
    ("prestamo_personal", "¿Tiene préstamo personal?", "Cliente", "Categórica"),
    ("tipo_contacto", "Medio de contacto (celular / fijo)", "Campaña", "Categórica"),
    ("mes / dia_semana", "Mes y día del último contacto", "Campaña", "Categórica"),
    ("duracion_seg", "Duración de la última llamada (seg) — solo se conoce después de llamar", "Campaña", "Numérica"),
    ("llamadas_campania", "Nº de llamadas a este cliente en esta campaña", "Campaña", "Numérica"),
    ("dias_desde_ultimo_contacto", "Días desde el contacto de una campaña anterior (-1 = nunca)", "Historial", "Numérica"),
    ("contactos_previos", "Nº de contactos en campañas anteriores", "Historial", "Numérica"),
    ("resultado_anterior", "Resultado de la campaña anterior", "Historial", "Categórica"),
    ("tasa_var_empleo", "Tasa de variación del empleo (trimestral)", "Macroeconomía", "Numérica"),
    ("ipc", "Índice de precios al consumidor (mensual)", "Macroeconomía", "Numérica"),
    ("confianza_consumidor", "Índice de confianza del consumidor (mensual)", "Macroeconomía", "Numérica"),
    ("euribor_3m", "Tipo de interés Euribor a 3 meses (diario)", "Macroeconomía", "Numérica"),
    ("num_empleados", "Nº de empleados del banco (trimestral, miles)", "Macroeconomía", "Numérica"),
    ("suscribio", "¿El cliente contrató el depósito a plazo? (variable objetivo)", "Objetivo", "Binaria"),
], columns=["Variable", "Descripción", "Grupo", "Tipo"])


CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.02em;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0F1B33 0%, #0B1220 100%); border-right: 1px solid rgba(45,212,191,0.15);}

.hero {
  padding: 1.8rem 2rem; border-radius: 20px; margin-bottom: 1.4rem;
  background: radial-gradient(1200px 300px at 10% -20%, rgba(45,212,191,0.35), transparent 60%),
              radial-gradient(800px 300px at 100% 0%, rgba(129,140,248,0.30), transparent 60%),
              linear-gradient(135deg, #111B2E 0%, #0F172A 100%);
  border: 1px solid rgba(148,163,184,0.15);
}
.hero h1 {margin: 0; font-size: 2.05rem; color: #F8FAFC;}
.hero p {margin: .4rem 0 0 0; color: #94A3B8; font-size: 1.02rem;}
.hero .tag {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem;
  background: rgba(45,212,191,.15); color:#5EEAD4; border:1px solid rgba(45,212,191,.35); margin-bottom:.6rem;}

.kpi {
  background: linear-gradient(145deg, #111B2E, #0E1729);
  border: 1px solid rgba(148,163,184,0.14); border-top: 3px solid #2DD4BF;
  border-radius: 16px; padding: 1rem 1.2rem; height: 100%;
  box-shadow: 0 8px 24px rgba(0,0,0,.25); transition: transform .15s ease, border-color .15s ease;
}
.kpi:hover {transform: translateY(-2px); border-color: rgba(45,212,191,.6);}
.kpi .lbl {color:#94A3B8; font-size:.78rem; text-transform: uppercase; letter-spacing:.07em;}
.kpi .val {color:#F8FAFC; font-size:1.75rem; font-weight:700; line-height:1.25; margin-top:.2rem;}
.kpi .sub {color:#64748B; font-size:.8rem; margin-top:.15rem;}

.caja {border-radius: 14px; padding: .9rem 1.1rem; margin: .4rem 0 .9rem 0; font-size: .95rem; line-height: 1.5;}
.caja b {color: #F8FAFC;}
.caja.idea {background: rgba(45,212,191,.08); border-left: 4px solid #2DD4BF;}
.caja.aprende {background: rgba(129,140,248,.10); border-left: 4px solid #818CF8;}
.caja.alerta {background: rgba(245,158,11,.10); border-left: 4px solid #F59E0B;}
.caja .t {font-weight: 700; display:block; margin-bottom: .2rem; text-transform: uppercase; font-size: .78rem; letter-spacing: .05em;}

.seccion {font-size: 1.22rem; font-weight: 700; color:#E2E8F0; margin: 1.2rem 0 .35rem 0;
  padding-bottom:.3rem; border-bottom: 1px solid rgba(148,163,184,.15);}
.paso {display:flex; gap:.8rem; align-items:flex-start; margin:.5rem 0;}
.paso .n {min-width: 28px; height: 28px; border-radius: 50%; background: #2DD4BF; color:#0B1220;
  font-weight: 800; font-size: .85rem; display:flex; align-items:center; justify-content:center;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {background: #111B2E; border-radius: 10px 10px 0 0; padding: 8px 16px;}
.stTabs [aria-selected="true"] {background: rgba(45,212,191,.15) !important;}
div[data-testid="stExpander"] {border-radius: 12px; border: 1px solid rgba(148,163,184,.15);}
</style>
"""


def aplicar_estilos() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(titulo: str, subtitulo: str, etiqueta: str = "") -> None:
    tag = f'<span class="tag">{etiqueta}</span><br>' if etiqueta else ""
    st.markdown(f'<div class="hero">{tag}<h1>{titulo}</h1><p>{subtitulo}</p></div>', unsafe_allow_html=True)


def kpi(col, etiqueta: str, valor: str, sub: str = "") -> None:
    col.markdown(
        f'<div class="kpi"><div class="lbl">{etiqueta}</div>'
        f'<div class="val">{valor}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def caja(texto: str, tipo: str = "idea", titulo: str | None = None) -> None:
    titulos = {"idea": "Hallazgo", "aprende": "Nota metodológica", "alerta": "Atención"}
    t = titulo or titulos.get(tipo, "")
    st.markdown(f'<div class="caja {tipo}"><span class="t">{t}</span>{texto}</div>', unsafe_allow_html=True)


def seccion(texto: str) -> None:
    st.markdown(f'<div class="seccion">{texto}</div>', unsafe_allow_html=True)


def tasa_por(df: pd.DataFrame, col: str, orden: list | None = None) -> pd.DataFrame:
    # Agrupa por una columna categórica calculando volumen total, conteo de suscritos y porcentaje de conversión
    t = (df.groupby(col, observed=True)["suscribio"]
           .agg(clientes="size", suscritos="sum", tasa="mean").reset_index())
    t["tasa"] = t["tasa"] * 100
    if orden:
        t[col] = pd.Categorical(t[col], categories=[o for o in orden if o in t[col].values], ordered=True)
        t = t.sort_values(col)
    return t


def fmt_num(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def fmt_pct(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}%".replace(".", ",")
