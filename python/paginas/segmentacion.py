import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modelo import segmentar
from utils import C_PRIM, C_SEC, PALETA, caja, datos_filtrados, fmt_pct, hero, seccion

df = datos_filtrados()
hero("Segmentación de clientes (K-Means)", "Aprendizaje no supervisado: partición de la cartera en grupos "
     "homogéneos sin utilizar la etiqueta de contratación.", "Paso 5 · Clustering")

c1, c2 = st.columns([1, 2.3])
with c1:
    VARS = {"Edad": "edad", "Llamadas en la campaña": "llamadas_campania", "Contactos previos": "contactos_previos",
            "Euribor 3m": "euribor_3m", "Confianza del consumidor": "confianza_consumidor",
            "Duración llamada": "duracion_seg"}
    elegidas = st.multiselect("Variables para agrupar", list(VARS),
                              default=["Edad", "Llamadas en la campaña", "Contactos previos", "Euribor 3m"])
    k = st.slider("Número de grupos (k)", 2, 8, 4)
    caja("<b>K-Means</b> minimiza la suma de distancias cuadráticas internas respecto a <i>k</i> centroides. "
         "Las variables se estandarizan previamente (media 0, desviación estándar 1) para igualar escalas.",
         "aprende", "Funcionamiento del algoritmo")

if len(elegidas) < 2:
    st.warning("Selecciona al menos 2 variables numéricas para ejecutar la segmentación.")
    st.stop()

cols = tuple(VARS[e] for e in elegidas)
base = df[list(cols) + ["suscribio"]].reset_index(drop=True)
etiquetas, inercias, sil = segmentar(base[list(cols)], cols, k)
base["Grupo"] = [f"G{e + 1}" for e in etiquetas]

with c2:
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=list(range(2, 9)), y=inercias, mode="lines+markers",
                                   line=dict(color=C_PRIM, width=3), marker=dict(size=9)))
        fig.add_vline(x=k, line_dash="dot", line_color=C_SEC)
        fig.update_layout(height=300, title="Método del codo (inercia intra-cluster)", xaxis_title="k", yaxis_title="Inercia")
        st.plotly_chart(fig, width="stretch")
    with b:
        st.metric("Coeficiente de silueta", f"{sil:.2f}",
                  help="Rango [-1, 1]. Evalúa cohesión interna frente a separación respecto al cluster vecino más cercano.")
        caja("El punto de inflexión de la curva de inercia sugiere un equilibrio entre parsimonia y compacidad. "
             "Valores de <b>silueta</b> superiores a 0,25 indican particiones diferenciadas.", "aprende")

# Calcula el tamaño, tasa de conversión a posteriori y media de cada atributo por cluster
perfil = base.groupby("Grupo").agg(clientes=("suscribio", "size"), conversion=("suscribio", "mean"),
                                   **{c: (c, "mean") for c in cols}).reset_index()
perfil["conversion"] *= 100

seccion("Perfil medio de cada grupo")
c1, c2 = st.columns([1.3, 1])
with c1:
    show = perfil.rename(columns={v: k_ for k_, v in VARS.items()})
    st.dataframe(show.style.format({"conversion": "{:.1f}%", "clientes": "{:,}"}, precision=2)
                 .background_gradient(subset=["conversion"], cmap="BuGn"),
                 hide_index=True, width="stretch")
with c2:
    fig = px.bar(perfil, x="Grupo", y="conversion", color="Grupo", color_discrete_sequence=PALETA,
                 text=perfil["conversion"].map(lambda v: f"{v:.1f}%"), labels={"conversion": "Conversión (%)"})
    fig.update_layout(height=300, showlegend=False, title="Conversión observada por grupo")
    st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    # Re-escala los promedios de cada grupo al rango [0, 1] del dataset para superponerlos en coordenadas polares
    norm = perfil.copy()
    for c in cols:
        rng = base[c].max() - base[c].min()
        norm[c] = (perfil[c] - base[c].min()) / (rng if rng else 1)
    fig = go.Figure()
    for i, r in norm.iterrows():
        fig.add_scatterpolar(r=[r[c] for c in cols] + [r[cols[0]]], theta=list(elegidas) + [elegidas[0]],
                             fill="toself", name=r["Grupo"], line_color=PALETA[i % len(PALETA)], opacity=0.7)
    fig.update_layout(height=430, title="Radar: perfil normalizado (0 a 1)",
                      polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=True, range=[0, 1])))
    st.plotly_chart(fig, width="stretch")
with c2:
    x = st.selectbox("Eje X", elegidas, index=0)
    y = st.selectbox("Eje Y", elegidas, index=min(len(elegidas) - 1, 3))
    m = base.sample(min(4000, len(base)), random_state=0)
    fig = px.scatter(m, x=VARS[x], y=VARS[y], color="Grupo", color_discrete_sequence=PALETA, opacity=.6,
                     labels={VARS[x]: x, VARS[y]: y}, category_orders={"Grupo": sorted(base["Grupo"].unique())})
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")

mejor = perfil.loc[perfil["conversion"].idxmax()]
caja(f"El segmento <b>{mejor['Grupo']}</b> concentra la mayor conversión ({fmt_pct(mejor['conversion'])}) sobre "
     f"{mejor['clientes']:,} registros, asociado a entornos de Euribor reducido y antecedentes de contacto previo.")
