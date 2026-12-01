import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (C_GRIS, C_PRIM, C_SEC, COLOR_Y, ORDEN_DIA, ORDEN_MES, caja, datos_filtrados, fmt_pct,
                   hero, kpi, seccion, tasa_por)

df = datos_filtrados()
hero("Campaña y llamadas", "Evaluación de frecuencia óptima de contacto, estacionalidad, canal telefónico "
     "e impacto del historial previo.", "Paso 3 · Eficiencia comercial")

exito_prev = tasa_por(df, "resultado_anterior").set_index("resultado_anterior")["tasa"]
c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Conversión por celular", fmt_pct(df.loc[df.tipo_contacto == "Celular", "suscribio"].mean() * 100), "canal móvil")
kpi(c2, "Conversión por fijo", fmt_pct(df.loc[df.tipo_contacto == "Teléfono fijo", "suscribio"].mean() * 100), "línea fija")
kpi(c3, "Con éxito en campaña previa", fmt_pct(exito_prev.get("Éxito", 0)), "segmento de fidelización")
kpi(c4, "Clientes con >5 llamadas", fmt_pct((df.llamadas_campania > 5).mean() * 100),
    f"convierten {fmt_pct(df.loc[df.llamadas_campania > 5, 'suscribio'].mean() * 100)}")
st.write("")

seccion("Rendimientos decrecientes según número de llamadas")
c1, c2 = st.columns([2.2, 1])
with c1:
    tope = st.slider("Agrupar cola superior en N llamadas", 5, 30, 15)
    # Trunca valores extremos de llamadas en 'tope' para estabilizar la tasa de la cola derecha
    t = df.assign(ll=df["llamadas_campania"].clip(upper=tope)).groupby("ll")["suscribio"].agg(["mean", "size", "sum"]).reset_index()
    fig = go.Figure()
    fig.add_bar(x=t["ll"], y=t["size"], name="Clientes", marker_color="rgba(129,140,248,.5)")
    fig.add_scatter(x=t["ll"], y=t["mean"] * 100, name="Conversión (%)", yaxis="y2", mode="lines+markers",
                    line=dict(color=C_PRIM, width=3), marker=dict(size=9))
    fig.update_layout(height=420, xaxis=dict(title=f"Nº de llamadas en la campaña ({tope} = {tope} o más)", dtick=1),
                      yaxis=dict(title="Clientes"), yaxis2=dict(title="Conversión (%)", overlaying="y", side="right",
                                                                showgrid=False, rangemode="tozero"))
    st.plotly_chart(fig, width="stretch")
with c2:
    st.write("")
    caja("La efectividad cae de forma monótona: en la <b>1ª llamada</b> convierte ~13,0%, en la <b>5ª</b> baja a "
         "~7,5% y desde la <b>8ª</b> ronda el 4–6%. Superar 4 intentos eleva el costo por adquisición y genera fatiga comercial.")
    caja("<b>Rendimientos marginales decrecientes</b>: cada intento adicional aporta menor probabilidad incremental "
         "de cierre, lo que permite establecer un límite operativo de reintentos.", "aprende")

seccion("Estacionalidad mensual y semanal")
c1, c2 = st.columns(2)
with c1:
    t = tasa_por(df, "mes", ORDEN_MES)
    fig = go.Figure()
    fig.add_bar(x=t["mes"].astype(str), y=t["clientes"], name="Clientes", marker_color="rgba(129,140,248,.5)")
    fig.add_scatter(x=t["mes"].astype(str), y=t["tasa"], name="Conversión (%)", yaxis="y2",
                    mode="lines+markers", line=dict(color=C_PRIM, width=3))
    fig.update_layout(title="Volumen y conversión por mes", height=380,
                      yaxis2=dict(overlaying="y", side="right", showgrid=False, title="%"))
    st.plotly_chart(fig, width="stretch")
with c2:
    t = tasa_por(df, "dia_semana", ORDEN_DIA)
    fig = px.bar(t, x=t["dia_semana"].astype(str), y="tasa", text=t["tasa"].map(lambda v: f"{v:.1f}%"),
                 labels={"x": "", "tasa": "Conversión (%)"}, title="Conversión por día de la semana")
    fig.update_traces(marker_color=C_PRIM)
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")
caja("<b>Mayo</b> concentra un tercio de todas las llamadas pero registra la conversión más baja (6,4%), mientras que "
     "<b>marzo, septiembre, octubre y diciembre</b> superan el 43% con campañas focalizadas de bajo volumen. "
     "Entre días hábiles la variación es reducida (10% a 12%).")

c1, c2 = st.columns(2)
with c1:
    seccion("Resultado de la campaña anterior")
    t = tasa_por(df, "resultado_anterior")
    fig = px.bar(t, x="resultado_anterior", y="tasa", color="resultado_anterior",
                 color_discrete_map={"Éxito": C_PRIM, "Fracaso": C_SEC, "Sin campaña previa": C_GRIS},
                 text=t["tasa"].map(lambda v: f"{v:.1f}%"), custom_data=["clientes"],
                 labels={"tasa": "Conversión (%)", "resultado_anterior": ""})
    fig.update_traces(hovertemplate="%{x}<br>%{y:.1f}% · %{customdata[0]:,} clientes<extra></extra>")
    fig.update_layout(height=380, showlegend=False)
    st.plotly_chart(fig, width="stretch")
    caja("Quienes contrataron en una campaña previa presentan una conversión de <b>65,1%</b>, más de siete veces "
         "superior a la de clientes sin historial previo (8,8%).")
with c2:
    seccion("Canal de contacto")
    t = df.groupby(["tipo_contacto", "suscribio_txt"]).size().reset_index(name="n")
    fig = px.bar(t, x="tipo_contacto", y="n", color="suscribio_txt", barmode="relative",
                 color_discrete_map=COLOR_Y, labels={"n": "Clientes", "tipo_contacto": "", "suscribio_txt": "¿Suscribió?"},
                 category_orders={"suscribio_txt": ["No", "Sí"]})
    fig.update_layout(height=380, barnorm="percent", yaxis_title="% de clientes")
    st.plotly_chart(fig, width="stretch")
    caja("El contacto vía <b>celular</b> alcanza 14,7% de conversión frente a 5,2% en <b>teléfono fijo</b>, "
         "asociado tanto a mayor localizabilidad directa como a las campañas de 2009-2010.")

seccion("Duración de la llamada y exclusión por fuga de información")
c1, c2 = st.columns([2, 1])
with c1:
    # Discretiza la duración en minutos enteros hasta 20+ para visualizar la tasa empírica condicional
    d = df.assign(tramo=(df["duracion_seg"] // 60).clip(upper=20)).groupby("tramo")["suscribio"].agg(["mean", "size"]).reset_index()
    fig = px.area(d, x="tramo", y=d["mean"] * 100, labels={"tramo": "Duración (minutos, 20 = 20+)", "y": "Conversión (%)"})
    fig.update_traces(line_color=C_PRIM, fillcolor="rgba(45,212,191,.25)")
    fig.update_layout(height=380, yaxis_title="Conversión (%)", title="Conversión según duración de la llamada")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.write("")
    caja("Las llamadas superiores a 10 minutos convierten cerca del 49%, frente al 5% cuando duran menos de 5 minutos. "
         "Sin embargo, <b>la duración solo se conoce cuando la llamada ya terminó</b>. Incluirla para priorizar a quién "
         "llamar introduce <b>fuga de información (data leakage)</b>: infla artificialmente las métricas de validación y "
         "resulta inaplicable en producción. Por ello se excluye de todos los modelos predictivos.",
         "alerta", "Data leakage (fuga de información)")
