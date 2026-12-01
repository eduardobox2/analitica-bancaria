import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from modelo import (NOMBRES_MODELOS, VARS_CAT, VARS_NUM, coeficientes_logistica, curva_ganancia,
                    entrenar, importancia, metricas)
from utils import C_GRIS, C_PRIM, C_SEC, PALETA, caja, fmt_num, fmt_pct, hero, kpi, seccion

hero("Modelo predictivo", "Entrenamiento y validación sobre muestra independiente de tres clasificadores "
     "para estimar la probabilidad previa de suscripción.", "Paso 6 · Aprendizaje supervisado")

r = entrenar()

with st.expander("Metodología de entrenamiento y validación", expanded=False):
    pasos = [
        ("Selección de predictores", f"{len(VARS_NUM)} numéricos + {len(VARS_CAT)} categóricos. "
                                     "Se excluye <b>duracion_seg</b> para impedir fuga de información."),
        ("Partición train / test", f"75% entrenamiento ({fmt_num(r['n_train'])} registros) y 25% prueba "
                                   f"({fmt_num(r['n_test'])} registros) con muestreo estratificado."),
        ("Transformación", "Codificación One-Hot para variables categóricas y estandarización Z-score en el modelo lineal."),
        ("Corrección de desbalance", "Ponderación inversa a la frecuencia de clase durante el ajuste (class_weight / scale_pos_weight)."),
        ("Evaluación fuera de muestra", "Todas las métricas y curvas se calculan exclusivamente sobre el 25% reservado para prueba."),
    ]
    for i, (t, d) in enumerate(pasos, 1):
        st.markdown(f'<div class="paso"><div class="n">{i}</div><div><b>{t}</b> — {d}</div></div>', unsafe_allow_html=True)

seccion("Comparación de algoritmos")
tabla = r["tabla"]
mejor = tabla["AUC-ROC"].idxmax()
cols = st.columns(3)
for col, (nombre, desc) in zip(cols, NOMBRES_MODELOS.items()):
    etiqueta = f"{nombre} (Mejor AUC)" if nombre == mejor else nombre
    kpi(col, etiqueta, f"AUC {tabla.loc[nombre, 'AUC-ROC']:.3f}", desc)
st.write("")

c1, c2 = st.columns([1.25, 1])
with c1:
    fig = go.Figure()
    for i, (n, (fpr, tpr)) in enumerate(r["curvas"].items()):
        fig.add_scatter(x=fpr, y=tpr, name=f"{n} (AUC={tabla.loc[n, 'AUC-ROC']:.3f})", mode="lines",
                        line=dict(width=3, color=PALETA[i]))
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Clasificador aleatorio (AUC=0.5)", mode="lines", line=dict(dash="dot", color=C_GRIS))
    fig.update_layout(height=430, title="Curva ROC en conjunto de prueba", xaxis_title="Tasa de falsos positivos (1 - especificidad)",
                      yaxis_title="Tasa de verdaderos positivos (sensibilidad)", legend=dict(y=-0.25))
    st.plotly_chart(fig, width="stretch")
with c2:
    st.dataframe(tabla.style.format("{:.3f}").highlight_max(axis=0, color="rgba(45,212,191,.35)"), width="stretch")
    st.caption("Métricas calculadas con umbral de probabilidad 0,50 sobre el conjunto de prueba.")
    caja("El <b>AUC-ROC</b> mide la probabilidad de que el modelo asigne mayor puntaje a un suscriptor real elegido "
         "al azar que a un no suscriptor (0,50 = azar; 1,00 = separación perfecta).", "aprende")

seccion("Análisis de sensibilidad al umbral de decisión")
c1, c2 = st.columns([1, 2.2])
with c1:
    modelo_sel = st.selectbox("Modelo", list(NOMBRES_MODELOS), index=list(NOMBRES_MODELOS).index(mejor))
    umbral = st.slider("Umbral: clasificar como Sí cuando probabilidad >=", 0.05, 0.95, 0.50, 0.01)
    caja("Reducir el umbral amplía la cobertura de suscriptores reales (mayor <b>sensibilidad</b>) a costa de "
         "realizar más llamadas fallidas (menor <b>precisión</b>).", "aprende")

# Recalcula matriz de confusión y métricas puntuales para el modelo y umbral seleccionados
y, p = r["y_test"], r["probs"][modelo_sel]
m = metricas(y, p, umbral)
tn, fp, fn, tp = confusion_matrix(y, (p >= umbral).astype(int)).ravel()
with c2:
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Exactitud", fmt_pct(m["Exactitud"] * 100), "proporción total de aciertos")
    kpi(k2, "Precisión", fmt_pct(m["Precisión"] * 100), "éxito entre los llamados")
    kpi(k3, "Sensibilidad", fmt_pct(m["Sensibilidad (Recall)"] * 100), "suscriptores captados")
    kpi(k4, "F1-Score", f"{m['F1']:.3f}", "media armónica prec./sens.")
    a, b = st.columns(2)
    with a:
        z = [[tn, fp], [fn, tp]]
        txt = [[f"Verdaderos negativos<br><b>{tn:,}</b>", f"Falsos positivos<br><b>{fp:,}</b>"],
               [f"Falsos negativos<br><b>{fn:,}</b>", f"Verdaderos positivos<br><b>{tp:,}</b>"]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predice: No", "Predice: Sí"], y=["Real: No", "Real: Sí"],
                                   text=txt, texttemplate="%{text}", colorscale="Teal", showscale=False))
        fig.update_layout(height=320, title="Matriz de confusión", yaxis_autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with b:
        d = pd.DataFrame({"prob": p, "Real": np.where(y == 1, "Sí", "No")})
        fig = px.histogram(d, x="prob", color="Real", nbins=50, barmode="overlay", opacity=.7,
                           color_discrete_map={"Sí": C_PRIM, "No": C_GRIS}, histnorm="probability density",
                           labels={"prob": "Probabilidad estimada"})
        fig.add_vline(x=umbral, line_color=C_SEC, line_width=3, annotation_text="umbral")
        fig.update_layout(height=320, title="Densidad de probabilidades por clase real")
        st.plotly_chart(fig, width="stretch")

caja(f"Con umbral <b>{umbral:.2f}</b>, se contacta a <b>{tp + fp:,}</b> de {len(y):,} clientes "
     f"({(tp + fp) / len(y) * 100:.1f}%) y se concretan <b>{tp:,}</b> contratos, captando el "
     f"<b>{m['Sensibilidad (Recall)'] * 100:.0f}%</b> del total de interesados con una tasa de acierto de "
     f"<b>{m['Precisión'] * 100:.1f}%</b> (frente a {y.mean() * 100:.1f}% sin modelo).")

seccion("Curva de ganancia acumulada y Lift")
c1, c2 = st.columns([2, 1])
with c1:
    fig = go.Figure()
    for i, n in enumerate(NOMBRES_MODELOS):
        g = curva_ganancia(y, r["probs"][n]).iloc[::20]
        fig.add_scatter(x=g["pct_contactados"], y=g["pct_captados"], name=n, mode="lines", line=dict(width=3, color=PALETA[i]))
    fig.add_scatter(x=[0, 100], y=[0, 100], name="Selección aleatoria", mode="lines", line=dict(dash="dot", color=C_GRIS))
    fig.update_layout(height=400, xaxis_title="% de cartera contactada (ordenada por score)",
                      yaxis_title="% de suscriptores captados", legend=dict(y=-0.25))
    st.plotly_chart(fig, width="stretch")
with c2:
    g = curva_ganancia(y, r["probs"][mejor])
    cap20 = g.loc[g["pct_contactados"] >= 20, "pct_captados"].iloc[0]
    cap40 = g.loc[g["pct_contactados"] >= 40, "pct_captados"].iloc[0]
    st.metric("Contactando al 20% superior", f"{cap20:.0f}% captados", f"Lift x{cap20 / 20:.1f}")
    st.metric("Contactando al 40% superior", f"{cap40:.0f}% captados", f"Lift x{cap40 / 40:.1f}")
    caja("Al priorizar por probabilidad descendente, contactar únicamente al primer quintil (20%) permite captar "
         f"alrededor del <b>{cap20:.0f}%</b> de todos los cierres potenciales.", "aprende")

seccion("Importancia e influencia de variables")
t1, t2 = st.tabs(["Importancia por permutación", "Coeficientes de Regresión Logística"])
with t1:
    c1, c2 = st.columns([2, 1])
    imp_modelo = c2.radio("Modelo a inspeccionar", list(NOMBRES_MODELOS), index=list(NOMBRES_MODELOS).index(mejor))
    imp = importancia(imp_modelo)
    with c1:
        fig = px.bar(imp.tail(15), x="Importancia", y="Variable", orientation="h", error_x="Desv",
                     labels={"Importancia": "Pérdida media de AUC-ROC al permutar", "Variable": ""})
        fig.update_traces(marker_color=C_PRIM)
        fig.update_layout(height=480)
        st.plotly_chart(fig, width="stretch")
    with c2:
        caja("La <b>importancia por permutación</b> mide cuánto disminuye el AUC-ROC en prueba cuando se desordena "
             "aleatoriamente una columna manteniendo intactas las demás.", "aprende")
        caja("Los indicadores del ciclo económico (<b>num_empleados</b>, <b>tasa_var_empleo</b>, <b>euribor_3m</b>), "
             "el <b>canal</b> y el <b>historial de contacto</b> concentran la mayor capacidad predictiva.")
with t2:
    coef = coeficientes_logistica()
    top = pd.concat([coef.head(10), coef.tail(10)])
    fig = px.bar(top, x="Coeficiente", y="Variable", orientation="h", color=top["Coeficiente"] > 0,
                 color_discrete_map={True: C_PRIM, False: "#FB7185"}, custom_data=["Odds ratio"])
    fig.update_traces(hovertemplate="%{y}<br>coef = %{x:.3f}<br>odds ratio = %{customdata[0]:.2f}<extra></extra>")
    fig.update_layout(height=560, showlegend=False, title="10 mayores coeficientes positivos y negativos")
    st.plotly_chart(fig, width="stretch")
    caja("Valores positivos incrementan el log-odds de contratación y valores negativos lo reducen. "
         "El <b>odds ratio</b> (exp(coef)) expresa el factor multiplicativo sobre la razón de momios.", "aprende")
