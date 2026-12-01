import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (C_PRIM, ORDEN_EDAD, ORDEN_EDU, caja, datos_filtrados, fmt_pct, hero, seccion, tasa_por)

df = datos_filtrados()
media = df["suscribio"].mean() * 100
hero("Perfil de clientes", "Análisis de conversión según ocupación, edad, nivel educativo, "
     "estado civil y tenencia de productos financieros previos.", "Paso 2 · Análisis descriptivo")

c1, c2 = st.columns(2)
with c1:
    t = tasa_por(df, "trabajo").sort_values("tasa")
    fig = px.bar(t, x="tasa", y="trabajo", orientation="h", color="tasa", color_continuous_scale="Teal",
                 text=t["tasa"].map(lambda v: f"{v:.1f}%"), custom_data=["clientes"],
                 labels={"tasa": "Conversión (%)", "trabajo": ""}, title="Conversión por tipo de trabajo")
    fig.add_vline(x=media, line_dash="dot", line_color="#F59E0B", annotation_text="media")
    fig.update_traces(hovertemplate="%{y}<br>%{x:.1f}% · %{customdata[0]:,} clientes<extra></extra>")
    fig.update_layout(height=460, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
with c2:
    # Filtra edades con al menos 30 registros para evitar tasas distorsionadas por muestras mínimas
    edad = df.groupby("edad")["suscribio"].agg(["mean", "size"]).reset_index()
    edad = edad[edad["size"] >= 30]
    fig = px.scatter(edad, x="edad", y=edad["mean"] * 100, size="size", color=edad["mean"] * 100,
                     color_continuous_scale="Teal", labels={"y": "Conversión (%)", "edad": "Edad", "size": "clientes"},
                     title="Conversión por edad (tamaño = nº de clientes)")
    fig.update_layout(height=460, coloraxis_showscale=False, yaxis_title="Conversión (%)")
    st.plotly_chart(fig, width="stretch")

top = tasa_por(df, "trabajo").sort_values("tasa", ascending=False)
caja(f"Los perfiles <b>{top.iloc[0]['trabajo']}</b> ({fmt_pct(top.iloc[0]['tasa'])}) y <b>{top.iloc[1]['trabajo']}</b> "
     f"({fmt_pct(top.iloc[1]['tasa'])}) duplican con holgura la conversión media ({fmt_pct(media)}). "
     "Por edad se observa un patrón en <b>U</b>: menores de 25 y mayores de 60 presentan tasas muy superiores "
     "al tramo de 30 a 55 años, etapa con mayor carga crediticia familiar.")

seccion("Cruce bivariado de características")
opciones = {"Grupo de edad": ("grupo_edad", ORDEN_EDAD), "Estado civil": ("estado_civil", None),
            "Educación": ("educacion", ORDEN_EDU), "Hipoteca": ("hipoteca", None),
            "Préstamo personal": ("prestamo_personal", None), "Trabajo": ("trabajo", None),
            "Tipo de contacto": ("tipo_contacto", None)}
a, b, c = st.columns([1, 1, 1])
fila = a.selectbox("Filas", list(opciones), index=0)
col = b.selectbox("Columnas", list(opciones), index=1)
metrica = c.radio("Mostrar", ["Conversión (%)", "Nº de clientes"], horizontal=True)
if fila == col:
    st.info("Selecciona dos variables distintas para construir la tabla cruzada.")
else:
    # Calcula tabla dinámica de tasa media o conteo respetando el orden natural de las categorías ordinales
    vf, of = opciones[fila]
    vc, oc = opciones[col]
    piv = df.pivot_table(index=vf, columns=vc, values="suscribio",
                         aggfunc="mean" if metrica.startswith("Conv") else "size")
    if metrica.startswith("Conv"):
        piv = piv * 100
    if of:
        piv = piv.reindex([o for o in of if o in piv.index])
    if oc:
        piv = piv[[o for o in oc if o in piv.columns]]
    fig = px.imshow(piv.round(1), text_auto=True, aspect="auto", color_continuous_scale="Teal",
                    labels=dict(x=col, y=fila, color=metrica))
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")
    caja("La matriz cruzada expone efectos conjuntos entre dos atributos. Alterna a <i>Nº de clientes</i> para "
         "comprobar que las celdas con mayor tasa cuenten con volumen representativo.", "aprende")

c1, c2 = st.columns([1.2, 1])
with c1:
    seccion("Jerarquía: educación y trabajo")
    sb = df.groupby(["educacion", "trabajo"]).agg(clientes=("suscribio", "size"), tasa=("suscribio", "mean")).reset_index()
    sb["tasa"] *= 100
    fig = px.sunburst(sb, path=["educacion", "trabajo"], values="clientes", color="tasa",
                      color_continuous_scale="Teal", color_continuous_midpoint=media)
    fig.update_traces(hovertemplate="<b>%{label}</b><br>%{value:,} clientes<br>conversión %{color:.1f}%<extra></extra>")
    fig.update_layout(height=480, coloraxis_colorbar_title="Conv. %")
    st.plotly_chart(fig, width="stretch")
    st.caption("Haz clic en un sector para expandir el nivel interior. Área = volumen; color = tasa de conversión.")
with c2:
    seccion("Productos financieros previos")
    # Consolida tasas de conversión de hipoteca, préstamo y mora excluyendo niveles residuales (<30 casos)
    prods = []
    for v, n in [("hipoteca", "Hipoteca"), ("prestamo_personal", "Préstamo personal"), ("mora_credito", "Crédito en mora")]:
        t = tasa_por(df, v)
        t = t[t["clientes"] >= 30]
        t["producto"] = n
        t = t.rename(columns={v: "tiene"})
        prods.append(t)
    p = pd.concat(prods)
    fig = px.bar(p, x="producto", y="tasa", color="tiene", barmode="group",
                 color_discrete_map={"Sí": "#F59E0B", "No": C_PRIM, "Desconocido": "#64748B"},
                 category_orders={"tiene": ["No", "Sí", "Desconocido"]},
                 text=p["tasa"].map(lambda v: f"{v:.1f}%"), labels={"tasa": "Conversión (%)", "producto": "", "tiene": "¿Lo tiene?"})
    fig.update_layout(height=480)
    st.plotly_chart(fig, width="stretch")
    caja("La tenencia de hipoteca o préstamo personal apenas altera la propensión a contratar. En cambio, quienes "
         "registran estado <b>Desconocido</b> en mora crediticia convierten la mitad que quienes declaran <b>No</b>.", "idea")
