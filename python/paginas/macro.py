import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots

from utils import C_PRIM, C_SEC, C_TER, caja, datos_filtrados, hero, seccion

df = datos_filtrados()
hero("Contexto económico", "Evolución mensual de las campañas entre mayo de 2008 y noviembre de 2010 "
     "frente a los indicadores macroeconómicos de la zona euro.", "Paso 4 · Macroeconomía")

MACRO = {"Euribor 3 meses (%)": "euribor_3m", "Nº de empleados (miles)": "num_empleados",
         "Variación del empleo": "tasa_var_empleo", "Confianza del consumidor": "confianza_consumidor",
         "IPC": "ipc"}

# Agrega por periodo mensual (YYYY-MM) el volumen de llamadas, la tasa de éxito y el promedio de cada indicador macro
t = (df.groupby("periodo").agg(clientes=("suscribio", "size"), tasa=("suscribio", "mean"),
                               **{v: (v, "mean") for v in MACRO.values()}).reset_index())
t["tasa"] *= 100

ind = st.segmented_control("Indicador económico a comparar", list(MACRO), default="Euribor 3 meses (%)")
ind = ind or "Euribor 3 meses (%)"
v = MACRO[ind]

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06,
                    specs=[[{"secondary_y": True}], [{}]])
fig.add_scatter(x=t["periodo"], y=t["tasa"], name="Conversión (%)", mode="lines+markers",
                line=dict(color=C_PRIM, width=3), row=1, col=1)
fig.add_scatter(x=t["periodo"], y=t[v], name=ind, mode="lines", line=dict(color=C_SEC, width=3, dash="dot"),
                row=1, col=1, secondary_y=True)
fig.add_bar(x=t["periodo"], y=t["clientes"], name="Clientes llamados", marker_color=C_TER, opacity=.6, row=2, col=1)
fig.add_vrect(x0="2008-08", x1="2008-10", fillcolor="rgba(244,114,182,.12)", line_width=0,
              annotation_text="Choque financiero sep-2008", annotation_position="top left", row=1, col=1)
fig.update_yaxes(title_text="Conversión (%)", row=1, col=1)
fig.update_yaxes(title_text=ind, secondary_y=True, showgrid=False, row=1, col=1)
fig.update_yaxes(title_text="Llamadas", row=2, col=1)
fig.update_layout(height=600, title="Evolución mensual: conversión, indicador macro y volumen", hovermode="x unified")
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    caja("Con el recorte del <b>Euribor 3M</b> desde ~4,9% en 2008 hasta menos de 1,0% en 2009–2010, la conversión "
         "ascendió de ~5% a niveles cercanos al 50%. Simultáneamente, el banco pasó de miles de llamadas mensuales "
         "a unos pocos cientos: convergen mayor preferencia por ahorro seguro y mayor selectividad comercial.")
with c2:
    caja("<b>Variable de confusión</b>: el paso del tiempo modifica simultáneamente las tasas de interés y la "
         "estrategia de selección de clientes del banco. Por ello el indicador captura poder predictivo real sobre el "
         "entorno, sin implicar un efecto causal aislado.", "aprende", "Variables de confusión")

seccion("Relación mensual indicador vs. conversión")
c1, c2 = st.columns([2, 1])
with c1:
    fig = px.scatter(t, x=v, y="tasa", size="clientes", color="periodo",
                     labels={v: ind, "tasa": "Conversión (%)"}, color_discrete_sequence=px.colors.sequential.Teal_r)
    fig.update_layout(height=420, showlegend=False, title="Cada burbuja representa un mes (tamaño = llamadas realizadas)")
    st.plotly_chart(fig, width="stretch")
with c2:
    # Compara la correlación desagregada por individuo frente a la correlación agregada por promedio mensual
    r = df[[v, "suscribio"]].corr().iloc[0, 1]
    rm = t[[v, "tasa"]].corr().iloc[0, 1]
    st.metric("Correlación a nivel cliente", f"{r:.2f}")
    st.metric("Correlación a nivel mensual", f"{rm:.2f}")
    caja("La agregación mensual promedia la variabilidad individual y magnifica la correlación lineal. "
         "Inferir comportamiento individual directo desde promedios agregados constituye la <b>falacia ecológica</b>.", "aprende")

with st.expander("Ver tabla mensual consolidada"):
    st.dataframe(t.round(3), hide_index=True, width="stretch")
