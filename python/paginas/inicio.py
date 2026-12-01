import plotly.express as px
import streamlit as st

from utils import (C_GRIS, C_PRIM, DICCIONARIO, caja, datos_filtrados, fmt_num, fmt_pct,
                   hero, kpi, seccion)

df = datos_filtrados()

hero("Analítica Bancaria: ¿quién contratará un depósito?",
     "Análisis integral de 41.176 llamadas de marketing bancario: exploración de variables, "
     "identificación de patrones comerciales y modelo de Machine Learning para predecir la suscripción.",
     "Data Science · Banca · Marketing")

# Calcula los cinco indicadores de resumen sobre el subconjunto activo
tasa = df["suscribio"].mean() * 100
c1, c2, c3, c4, c5 = st.columns(5)
kpi(c1, "Clientes contactados", fmt_num(len(df)), "registros analizados")
kpi(c2, "Contrataron", fmt_num(df["suscribio"].sum()), "depósitos a plazo")
kpi(c3, "Tasa de conversión", fmt_pct(tasa), "aprox. 1 de cada %d" % round(100 / max(tasa, 0.1)))
kpi(c4, "Llamadas totales", fmt_num(df["llamadas_campania"].sum()),
    f"{df['llamadas_campania'].mean():.1f} por cliente".replace(".", ","))
kpi(c5, "Duración media", f"{df['duracion_seg'].mean() / 60:.1f} min".replace(".", ","), "por llamada")

st.write("")
izq, der = st.columns([1.15, 1])
with izq:
    seccion("El problema de negocio")
    st.markdown(
        """
Un banco portugués realizó campañas de **telemarketing** para colocar un **depósito a plazo fijo**
(el cliente mantiene su capital durante un plazo acordado a cambio de una tasa de interés).

Cada llamada implica costo operativo y tiempo de agentes, mientras que **la mayoría de contactos rechaza la oferta**. La pregunta central es:

> **¿Podemos estimar quién va a contratar *antes* de realizar la llamada para priorizar los recursos comerciales?**
"""
    )
    seccion("Cómo recorrer este dashboard")
    pasos = [
        ("Exploración", "revisión de distribuciones, correlaciones y calidad de las variables."),
        ("Análisis descriptivo", "evaluación por perfil demográfico, gestión de llamadas y ciclo macroeconómico."),
        ("Segmentación", "agrupación no supervisada de clientes similares mediante K-Means."),
        ("Modelo predictivo", "entrenamiento, comparación y evaluación rigurosa de tres algoritmos."),
        ("Simulación y negocio", "predicción individual en vivo y cálculo del retorno económico por umbral."),
    ]
    for i, (t, d) in enumerate(pasos, 1):
        st.markdown(f'<div class="paso"><div class="n">{i}</div><div><b>{t}</b> — {d}</div></div>',
                    unsafe_allow_html=True)

with der:
    seccion("La variable objetivo")
    # Cuenta frecuencias de No y Sí garantizando cero cuando un filtro deja una sola clase
    cnt = (df["suscribio_txt"].value_counts()
           .reindex(["No", "Sí"], fill_value=0)
           .rename_axis("suscribio_txt")
           .reset_index(name="count"))
    fig = px.pie(cnt, names="suscribio_txt", values="count", hole=0.62, color="suscribio_txt",
                 color_discrete_map={"Sí": C_PRIM, "No": C_GRIS})
    fig.update_traces(textinfo="percent+label", textfont_size=14, sort=False)
    fig.update_layout(showlegend=False, height=330,
                      annotations=[dict(text=f"<b>{fmt_pct(tasa)}</b><br>dijo sí", showarrow=False,
                                        font=dict(size=20, color="#E5ECF6"))])
    st.plotly_chart(fig, width="stretch")
    caja("Las clases están <b>desbalanceadas</b>: existen cerca de 8 respuestas negativas por cada positiva. "
         "Un clasificador trivial que prediga siempre “No” alcanzaría ~88,7% de exactitud sin captar ningún contrato. "
         "Por ello se evalúa con <b>AUC-ROC</b>, <b>AUC-PR</b>, <b>precisión</b> y <b>sensibilidad</b>.",
         "aprende", "Concepto clave: desbalance de clases")

seccion("Diccionario de datos")
grupo = st.segmented_control("Grupo de variables", DICCIONARIO["Grupo"].unique().tolist(),
                             selection_mode="multi", default=DICCIONARIO["Grupo"].unique().tolist(),
                             label_visibility="collapsed")
st.dataframe(DICCIONARIO[DICCIONARIO["Grupo"].isin(grupo or [])], hide_index=True, width="stretch")

with st.expander("Ver una muestra de los datos"):
    n = st.slider("Filas a mostrar", 5, 100, 10)
    st.dataframe(df.sample(min(n, len(df)), random_state=1), width="stretch")
    st.download_button("Descargar datos filtrados (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "banco_filtrado.csv", "text/csv")
