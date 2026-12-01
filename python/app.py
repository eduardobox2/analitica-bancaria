import os

# Fija el conteo de núcleos para evitar llamadas a wmic deprecadas por joblib en Windows
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 2))

import streamlit as st

from utils import aplicar_estilos, cargar_datos, fmt_num

st.set_page_config(page_title="Analítica Bancaria", layout="wide", initial_sidebar_state="expanded")
aplicar_estilos()

df = cargar_datos()

# Registra la estructura multipágina agrupada por etapa analítica
paginas = {
    "Panorama": [
        st.Page("paginas/inicio.py", title="Inicio", default=True),
    ],
    "Análisis descriptivo": [
        st.Page("paginas/exploracion.py", title="Exploración de datos"),
        st.Page("paginas/clientes.py", title="Perfil de clientes"),
        st.Page("paginas/campania.py", title="Campaña y llamadas"),
        st.Page("paginas/macro.py", title="Contexto económico"),
        st.Page("paginas/segmentacion.py", title="Segmentación (clusters)"),
    ],
    "Machine Learning": [
        st.Page("paginas/modelo_pred.py", title="Modelo predictivo"),
        st.Page("paginas/simulador.py", title="Simulador de cliente"),
        st.Page("paginas/negocio.py", title="Impacto en el negocio"),
    ],
    "Cierre": [
        st.Page("paginas/conclusiones.py", title="Conclusiones"),
    ],
}
pg = st.navigation(paginas)

# Aplica filtros transversales sobre las vistas descriptivas y guarda el resultado en session_state
with st.sidebar:
    st.markdown("### Filtros globales")
    st.caption("Afectan a las páginas de análisis descriptivo. El modelo predictivo entrena siempre con la base completa.")

    anios = st.pills("Año", sorted(df["anio"].unique()), selection_mode="multi",
                     default=sorted(df["anio"].unique()))
    edad = st.slider("Edad", int(df["edad"].min()), int(df["edad"].max()),
                     (int(df["edad"].min()), int(df["edad"].max())))
    contacto = st.segmented_control("Tipo de contacto", ["Celular", "Teléfono fijo"],
                                    selection_mode="multi", default=["Celular", "Teléfono fijo"])
    trabajos = st.multiselect("Trabajo", sorted(df["trabajo"].unique()), placeholder="Todos")

    f = df[df["anio"].isin(anios or df["anio"].unique())
           & df["edad"].between(*edad)
           & df["tipo_contacto"].isin(contacto or df["tipo_contacto"].unique())]
    if trabajos:
        f = f[f["trabajo"].isin(trabajos)]
    st.session_state["df_filtrado"] = f

    pct = len(f) / len(df) * 100
    st.progress(pct / 100, text=f"**{fmt_num(len(f))}** clientes seleccionados ({pct:.0f}%)")
    st.divider()
    st.caption("Fuente: Bank Marketing (UCI) — campañas telefónicas de un banco portugués, 2008-2010.")

if f.empty:
    st.warning("Los filtros seleccionados no dejan ningún cliente. Amplía la selección en la barra lateral.")
    st.stop()

pg.run()
