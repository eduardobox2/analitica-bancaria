import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modelo import NOMBRES_MODELOS, VARIABLES, entrenar
from utils import (C_PRIM, C_SEC, ORDEN_DIA, ORDEN_EDU, ORDEN_MES, caja, cargar_datos, hero, seccion)

hero("Simulador de cliente", "Estimación en tiempo real de la probabilidad de contratación para un perfil "
     "individual bajo distintos escenarios macroeconómicos.", "Paso 7 · Predicción individual")

df = cargar_datos()
r = entrenar()
mejor = r["tabla"]["AUC-ROC"].idxmax()

# Valores medianos históricos reales de 2008, 2009 y 2010 para parametrizar el entorno macroeconómico
ESCENARIOS = {
    "Expansión (2008, Euribor ~4,96%)": dict(tasa_var_empleo=1.4, ipc=93.918, confianza_consumidor=-41.8,
                                             euribor_3m=4.958, num_empleados=5228.1),
    "Recesión (2009, Euribor ~1,29%)": dict(tasa_var_empleo=-1.8, ipc=92.893, confianza_consumidor=-46.2,
                                            euribor_3m=1.291, num_empleados=5099.1),
    "Tasas mínimas (2010, Euribor ~0,85%)": dict(tasa_var_empleo=-1.7, ipc=94.055, confianza_consumidor=-39.8,
                                                 euribor_3m=0.846, num_empleados=4991.6),
}

with st.form("cliente"):
    seccion("Atributos del cliente")
    c1, c2, c3, c4 = st.columns(4)
    edad = c1.slider("Edad", 18, 95, 35)
    trabajos_ord = sorted(df["trabajo"].unique())
    trabajo = c2.selectbox("Trabajo", trabajos_ord, index=trabajos_ord.index("Administrativo"))
    civil = c3.selectbox("Estado civil", ["Casado", "Soltero", "Divorciado", "Desconocido"])
    edu = c4.selectbox("Educación", ORDEN_EDU, index=6)
    c1, c2, c3, c4 = st.columns(4)
    mora = c1.radio("¿Crédito en mora?", ["No", "Desconocido", "Sí"], horizontal=True)
    hip = c2.radio("¿Hipoteca?", ["No", "Sí", "Desconocido"], horizontal=True)
    pres = c3.radio("¿Préstamo personal?", ["No", "Sí", "Desconocido"], horizontal=True)
    contacto = c4.radio("Contacto", ["Celular", "Teléfono fijo"], horizontal=True)

    seccion("Gestión de campaña e historial")
    c1, c2, c3, c4 = st.columns(4)
    mes = c1.select_slider("Mes", ORDEN_MES, value="May")
    dia = c2.select_slider("Día", ORDEN_DIA, value="Jue")
    llamadas = c3.number_input("Llamadas en esta campaña", 1, 40, 1)
    previo = c4.selectbox("Resultado campaña anterior", ["Sin campaña previa", "Fracaso", "Éxito"])
    contactos = st.slider("Contactos en campañas anteriores", 0, 7, 0 if previo == "Sin campaña previa" else 1)

    seccion("Entorno macroeconómico y algoritmo")
    esc = st.radio("Escenario económico", list(ESCENARIOS), horizontal=True, index=1)
    modelo_sel = st.selectbox("Modelo", list(NOMBRES_MODELOS), index=list(NOMBRES_MODELOS).index(mejor))
    st.form_submit_button("Calcular probabilidad", type="primary", width="stretch")

# Ensambla el registro único respetando las reglas de coherencia entre resultado_anterior y contactado_antes
cliente = dict(edad=edad, trabajo=trabajo, estado_civil=civil, educacion=edu, mora_credito=mora, hipoteca=hip,
               prestamo_personal=pres, tipo_contacto=contacto, mes=mes, dia_semana=dia, llamadas_campania=llamadas,
               contactos_previos=contactos if previo != "Sin campaña previa" else 0,
               contactado_antes="Sí" if previo == "Éxito" else "No",
               resultado_anterior=previo, **ESCENARIOS[esc])
X = pd.DataFrame([cliente])[VARIABLES]
m = r["modelos"][modelo_sel]
prob = m.predict_proba(X)[0, 1]
base = df["suscribio"].mean()

c1, c2 = st.columns([1, 1.3])
with c1:
    color = "#FB7185" if prob < 0.2 else (C_SEC if prob < 0.5 else C_PRIM)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=prob * 100, number=dict(suffix="%", font=dict(size=54, color=color)),
        delta=dict(reference=base * 100, suffix=" pp vs media", relative=False, valueformat=".1f"),
        title=dict(text="Probabilidad estimada de contratación"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=color, thickness=0.3),
                   steps=[dict(range=[0, 20], color="rgba(251,113,133,.15)"),
                          dict(range=[20, 50], color="rgba(245,158,11,.15)"),
                          dict(range=[50, 100], color="rgba(45,212,191,.15)")],
                   threshold=dict(line=dict(color="#E5ECF6", width=3), value=base * 100))))
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")
    if prob >= 0.5:
        st.success("**Prioridad alta**: probabilidad elevada de suscripción; incluir en el primer tramo de llamadas.")
    elif prob >= 0.2:
        st.warning("**Prioridad media**: contactar según capacidad disponible del centro de llamadas.")
    else:
        st.error("**Prioridad baja**: probabilidad reducida bajo las condiciones actuales.")
    st.caption(f"La marca blanca indica la tasa base histórica de la cartera ({base * 100:.1f}%).")

with c2:
    # Evalúa curvas ICE variando un único atributo en su dominio mientras el resto del perfil permanece constante
    VARIAR = {"Edad": ("edad", np.arange(18, 91, 2)), "Llamadas en la campaña": ("llamadas_campania", np.arange(1, 21)),
              "Euribor 3m": ("euribor_3m", np.linspace(0.6, 5.0, 30)), "Mes": ("mes", ORDEN_MES),
              "Trabajo": ("trabajo", trabajos_ord), "Educación": ("educacion", ORDEN_EDU)}
    var = st.segmented_control("Sensibilidad marginal (variar un atributo):", list(VARIAR), default="Edad")
    var = var or "Edad"
    col, valores = VARIAR[var]
    Xs = pd.concat([X] * len(valores), ignore_index=True)
    Xs[col] = valores
    ps = m.predict_proba(Xs)[:, 1] * 100
    fig = go.Figure()
    if isinstance(valores[0], str):
        fig.add_bar(x=list(valores), y=ps, marker_color=[C_SEC if v == cliente[col] else C_PRIM for v in valores])
    else:
        fig.add_scatter(x=valores, y=ps, mode="lines", line=dict(color=C_PRIM, width=3), fill="tozeroy",
                        fillcolor="rgba(45,212,191,.15)")
        fig.add_vline(x=cliente[col], line_color=C_SEC, line_dash="dot", annotation_text="valor actual")
    fig.update_layout(height=340, title=f"Respuesta predicha al variar {var.lower()} (ceteris paribus)",
                      yaxis_title="Probabilidad (%)", xaxis_title=var)
    st.plotly_chart(fig, width="stretch")
    caja("Curva <b>ICE</b> (Individual Conditional Expectation): cuantifica cómo cambia la predicción de este cliente "
         "específico cuando se modifica un solo predictor manteniendo constantes los demás.", "aprende")

with st.expander("Comparar la estimación en los 3 algoritmos"):
    comp = pd.DataFrame({"Modelo": list(r["modelos"]),
                         "Probabilidad": [mm.predict_proba(X)[0, 1] * 100 for mm in r["modelos"].values()]})
    st.dataframe(comp.style.format({"Probabilidad": "{:.1f}%"}).bar(subset=["Probabilidad"], color="#2DD4BF55", vmin=0, vmax=100),
                 hide_index=True, width="stretch")
