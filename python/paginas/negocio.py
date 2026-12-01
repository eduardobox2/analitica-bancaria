import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modelo import NOMBRES_MODELOS, entrenar
from utils import C_GRIS, C_PRIM, C_SEC, caja, fmt_num, hero, kpi, seccion

hero("Impacto en el negocio", "Optimización económica del punto de corte según el costo unitario de llamada "
     "y el margen financiero por depósito captado.", "Paso 8 · Valor económico")

r = entrenar()
mejor = r["tabla"]["AUC-ROC"].idxmax()

c1, c2, c3, c4 = st.columns(4)
coste = c1.number_input("Coste por llamada (€)", 1.0, 100.0, 8.0, 0.5,
                        help="Costo operativo directo por cliente contactado.")
ingreso = c2.number_input("Beneficio por depósito contratado (€)", 10.0, 2000.0, 120.0, 10.0,
                          help="Margen neto aportado por cada contrato efectivo.")
escala = c3.number_input("Clientes en la próxima campaña", 1000, 1_000_000, 50_000, 1000)
modelo_sel = c4.selectbox("Modelo", list(NOMBRES_MODELOS), index=list(NOMBRES_MODELOS).index(mejor))

# Proyecta llamadas, contratos y beneficio neto del conjunto de prueba al tamaño objetivo 'escala' para 99 umbrales
y, p = r["y_test"], r["probs"][modelo_sel]
factor = escala / len(y)
umbrales = np.linspace(0.01, 0.99, 99)
filas = []
for u in umbrales:
    sel = p >= u
    tp = (y[sel] == 1).sum()
    n = sel.sum()
    filas.append({"umbral": u, "llamadas": n * factor, "contratos": tp * factor,
                  "beneficio": (tp * ingreso - n * coste) * factor})
res = pd.DataFrame(filas)
todos = (y.sum() * ingreso - len(y) * coste) * factor
opt = res.loc[res["beneficio"].idxmax()]

st.write("")
k1, k2, k3, k4 = st.columns(4)
kpi(k1, "Llamar a toda la base", f"{fmt_num(todos)} €", f"{fmt_num(escala)} llamadas")
kpi(k2, "Con modelo (umbral óptimo)", f"{fmt_num(opt['beneficio'])} €",
    f"{fmt_num(opt['llamadas'])} llamadas · umbral {opt['umbral']:.2f}")
kpi(k3, "Ganancia incremental", f"{fmt_num(opt['beneficio'] - todos)} €",
    "respecto a llamar a todos")
kpi(k4, "Llamadas ahorradas", f"{(1 - opt['llamadas'] / escala) * 100:.0f}%",
    f"captando el {opt['contratos'] / (y.sum() * factor) * 100:.0f}% de los contratos")

seccion("Curva de beneficio neto según umbral")
c1, c2 = st.columns([2.2, 1])
with c1:
    fig = go.Figure()
    fig.add_scatter(x=res["umbral"], y=res["beneficio"], name="Beneficio con el modelo", mode="lines",
                    line=dict(color=C_PRIM, width=4), fill="tozeroy", fillcolor="rgba(45,212,191,.12)")
    fig.add_hline(y=todos, line_dash="dot", line_color=C_SEC, annotation_text="Llamar a todos")
    fig.add_hline(y=0, line_color=C_GRIS)
    fig.add_scatter(x=[opt["umbral"]], y=[opt["beneficio"]], mode="markers+text", name="Óptimo",
                    marker=dict(size=14, color=C_SEC, symbol="diamond"), text=["Óptimo"], textposition="top center")
    fig.update_layout(height=430, xaxis_title="Umbral de probabilidad para llamar", yaxis_title="Beneficio neto (€)",
                      hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.write("")
    caja(f"Con un costo de <b>{coste:.0f} €</b> por llamada y un margen de <b>{ingreso:.0f} €</b> por contrato, "
         f"la probabilidad teórica de equilibrio es <b>{coste / ingreso:.1%}</b> (coste / beneficio).")
    caja("El punto de corte óptimo no tiene por qué ser 0,50: depende directamente de la relación entre el costo "
         "de contactar un falso positivo y el margen perdido por omitir un falso negativo.", "aprende")

seccion("Embudo comercial interactivo")
u = st.slider("Selecciona un umbral operativo", 0.01, 0.95, float(round(opt["umbral"], 2)), 0.01)
fila = res.iloc[(res["umbral"] - u).abs().argmin()]
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure(go.Funnel(y=["Clientes en cartera", "Llamados según modelo", "Contratos efectivos"],
                              x=[escala, fila["llamadas"], fila["contratos"]], textinfo="value+percent initial",
                              marker=dict(color=["#334155", "#818CF8", C_PRIM])))
    fig.update_layout(height=330, title=f"Embudo proyectado con umbral {u:.2f}")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.metric("Beneficio neto estimado", f"{fmt_num(fila['beneficio'])} €", f"{fmt_num(fila['beneficio'] - todos)} € vs. sin filtro")
    st.metric("Conversión efectiva sobre llamados", f"{fila['contratos'] / max(fila['llamadas'], 1) * 100:.1f}%",
              f"{fila['contratos'] / max(fila['llamadas'], 1) * 100 - y.mean() * 100:.1f} pp vs. base")
    st.metric("Costo de adquisición por contrato (CAC)", f"{fila['llamadas'] * coste / max(fila['contratos'], 1):.1f} €")
st.caption("Proyecciones calculadas sobre las tasas empíricas del conjunto de prueba reservado (25%).")
