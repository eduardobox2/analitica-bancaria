import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (C_PRIM, C_SEC, COLOR_Y, ORDEN_DIA, ORDEN_EDAD, ORDEN_EDU, ORDEN_MES,
                   caja, datos_filtrados, fmt_pct, hero, seccion, tasa_por)

df = datos_filtrados()
hero("Exploración de datos (EDA)",
     "Inspección estadística de distribuciones, asimetría, valores atípicos, asociaciones lineales y completitud.",
     "Paso 1 · Análisis exploratorio")

NUM = {"Edad": "edad", "Duración de la llamada (seg)": "duracion_seg", "Llamadas en la campaña": "llamadas_campania",
       "Contactos previos": "contactos_previos", "Euribor 3 meses": "euribor_3m",
       "Confianza del consumidor": "confianza_consumidor", "IPC": "ipc",
       "Variación del empleo": "tasa_var_empleo", "Nº empleados": "num_empleados"}
CAT = {"Trabajo": ("trabajo", None), "Estado civil": ("estado_civil", None), "Educación": ("educacion", ORDEN_EDU),
       "Grupo de edad": ("grupo_edad", ORDEN_EDAD), "Hipoteca": ("hipoteca", None),
       "Préstamo personal": ("prestamo_personal", None), "Crédito en mora": ("mora_credito", None),
       "Tipo de contacto": ("tipo_contacto", None), "Mes": ("mes", ORDEN_MES), "Día de la semana": ("dia_semana", ORDEN_DIA),
       "Resultado campaña anterior": ("resultado_anterior", None), "Contactado antes": ("contactado_antes", None)}

t1, t2, t3, t4 = st.tabs(["Variables numéricas", "Variables categóricas", "Correlaciones", "Calidad de datos"])

with t1:
    c1, c2 = st.columns([1, 3])
    with c1:
        nombre = st.selectbox("Variable", list(NUM.keys()))
        var = NUM[nombre]
        separar = st.toggle("Separar por respuesta (Sí/No)", True)
        log = st.toggle("Eje Y logarítmico", False)
        bins = st.slider("Nº de barras (bins)", 10, 100, 40)
        s = df[var]
        st.markdown("**Estadísticos descriptivos**")
        st.dataframe(s.describe().rename({"count": "n", "mean": "media", "std": "desv. típica", "min": "mínimo",
                                          "25%": "Q1 (25%)", "50%": "mediana", "75%": "Q3 (75%)", "max": "máximo"})
                     .round(2).to_frame(nombre), width="stretch")
    with c2:
        fig = px.histogram(df, x=var, color="suscribio_txt" if separar else None, nbins=bins,
                           barmode="overlay", opacity=0.75, color_discrete_map=COLOR_Y,
                           log_y=log, labels={var: nombre, "suscribio_txt": "¿Suscribió?"},
                           marginal="box", category_orders={"suscribio_txt": ["No", "Sí"]})
        if not separar:
            fig.update_traces(marker_color=C_PRIM)
        fig.update_layout(height=470, title=f"Distribución de {nombre.lower()}", bargap=0.03)
        st.plotly_chart(fig, width="stretch")

    # Calcula coeficiente de asimetría y conteo de atípicos mediante la regla 1.5 * IQR
    asim = s.skew()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    n_out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
    m_si, m_no = df.loc[df.suscribio == 1, var].mean(), df.loc[df.suscribio == 0, var].mean()
    a, b = st.columns(2)
    with a:
        forma = "simétrica" if abs(asim) < 0.5 else ("sesgada a la derecha (cola larga de valores altos)" if asim > 0
                                                       else "sesgada a la izquierda")
        caja(f"La distribución de <b>{nombre.lower()}</b> es <b>{forma}</b> (asimetría = {asim:.2f}). "
             f"Se detectan <b>{n_out:,}</b> valores atípicos según el criterio de 1,5 × IQR. "
             f"Media en clientes con respuesta <b>Sí</b>: {m_si:,.2f} · <b>No</b>: {m_no:,.2f}.")
    with b:
        caja("<b>Histograma</b>: muestra la frecuencia de observaciones por intervalo. "
             "<b>Diagrama de caja</b> (superior): delimita Q1 y Q3, marca la mediana y señala puntos fuera de "
             "1,5 × IQR. Mayor separación entre las curvas de Sí y No implica mayor capacidad discriminante.", "aprende")

with t2:
    c1, c2 = st.columns([1, 3])
    with c1:
        nombre_c = st.selectbox("Variable categórica", list(CAT.keys()))
        var_c, orden = CAT[nombre_c]
        ordenar = st.radio("Ordenar por", ["Tasa de conversión", "Nº de clientes", "Orden natural"], index=0 if not orden else 2)
    t = tasa_por(df, var_c, orden)
    if ordenar == "Tasa de conversión":
        t = t.sort_values("tasa", ascending=False)
    elif ordenar == "Nº de clientes":
        t = t.sort_values("clientes", ascending=False)
    t[var_c] = t[var_c].astype(str)
    with c2:
        # Combina barras de volumen en el eje primario con línea de conversión porcentual en el eje secundario
        fig = go.Figure()
        fig.add_bar(x=t[var_c], y=t["clientes"], name="Nº de clientes", marker_color="rgba(129,140,248,0.55)",
                    hovertemplate="%{x}<br>%{y:,} clientes<extra></extra>")
        fig.add_scatter(x=t[var_c], y=t["tasa"], name="Tasa de conversión (%)", yaxis="y2", mode="lines+markers+text",
                        line=dict(color=C_PRIM, width=3), marker=dict(size=10),
                        text=[f"{v:.1f}%" for v in t["tasa"]], textposition="top center",
                        hovertemplate="%{x}<br>%{y:.1f}% suscribió<extra></extra>")
        fig.add_hline(y=df["suscribio"].mean() * 100, line_dash="dot", line_color=C_SEC, yref="y2",
                      annotation_text="media global", annotation_font_color=C_SEC)
        fig.update_layout(height=470, title=f"{nombre_c}: volumen vs. conversión",
                          yaxis=dict(title="Clientes"),
                          yaxis2=dict(title="Conversión (%)", overlaying="y", side="right", showgrid=False,
                                      rangemode="tozero"))
        st.plotly_chart(fig, width="stretch")
    mejor, peor = t.loc[t["tasa"].idxmax()], t.loc[t["tasa"].idxmin()]
    caja(f"En <b>{nombre_c.lower()}</b>, la mayor conversión corresponde a <b>{mejor[var_c]}</b> "
         f"({fmt_pct(mejor['tasa'])}, {mejor['clientes']:,} clientes) y la menor a <b>{peor[var_c]}</b> "
         f"({fmt_pct(peor['tasa'])}). Las categorías de bajo tamaño muestral presentan mayor varianza.")
    caja("Las <b>barras</b> representan el tamaño del segmento y la <b>línea</b> su tasa de éxito. "
         "Contrastar ambas magnitudes evita sobrevalorar porcentajes altos en grupos con muy pocos registros.", "aprende")

with t3:
    c1, c2 = st.columns([1, 2.2])
    with c1:
        metodo = st.radio("Método", ["pearson", "spearman"], format_func=lambda m: m.capitalize(), horizontal=True)
        caja("El coeficiente de correlación oscila entre −1 y +1. <b>Pearson</b> evalúa proporcionalidad lineal; "
             "<b>Spearman</b> evalúa ordenamiento monótono sobre rangos. Asociación estadística no equivale a causalidad.", "aprende")
        cols = list(NUM.values()) + ["suscribio"]
        corr = df[cols].corr(method=metodo)
        top = corr["suscribio"].drop("suscribio").sort_values(key=abs, ascending=False)
        st.markdown("**Correlación con `suscribio`**")
        st.dataframe(top.round(3).to_frame("r"), width="stretch")
    with c2:
        # Enmascara el triángulo superior de la matriz de correlación para evitar valores duplicados simétricos
        etiquetas = list(NUM.keys()) + ["Suscribió"]
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        z = corr.where(~mask)
        fig = go.Figure(go.Heatmap(z=z.values, x=etiquetas, y=etiquetas, colorscale="RdBu_r", zmin=-1, zmax=1,
                                   text=np.where(mask, "", corr.round(2).astype(str)), texttemplate="%{text}",
                                   hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
        fig.update_layout(height=560, title="Matriz de correlación", yaxis_autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    caja("Los indicadores macroeconómicos (<b>euribor_3m</b>, <b>num_empleados</b>, <b>tasa_var_empleo</b>) exhiben "
         "correlaciones superiores a 0,90 entre sí (<b>multicolinealidad</b>). La variable <b>duracion_seg</b> presenta "
         "la mayor correlación con el objetivo, pero se excluye del modelo predictivo porque solo existe tras la llamada.")

with t4:
    seccion("Valores desconocidos por variable")
    # Cuantifica la presencia de la etiqueta 'Desconocido' heredada de los 'unknown' originales
    cats = [v for v, _ in CAT.values()]
    desc = (df[cats] == "Desconocido").sum().sort_values(ascending=True)
    desc = desc[desc > 0]
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = px.bar(x=desc.values / len(df) * 100, y=desc.index, orientation="h",
                     labels={"x": "% de registros 'Desconocido'", "y": ""}, text=[f"{v:,}" for v in desc.values])
        fig.update_traces(marker_color=C_SEC)
        fig.update_layout(height=320)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.metric("Valores nulos (NaN)", int(df.isna().sum().sum()))
        st.metric("Duplicados eliminados en ETL", 12)
        st.metric("Clientes sin contacto previo", fmt_pct((df["contactado_antes"] == "No").mean() * 100))
    caja("El archivo limpio carece de valores nulos, pero conserva la categoría explícita <b>Desconocido</b> "
         "(concentrada principalmente en <i>mora_credito</i> con 20,9%). Conservarla evita perder filas y captura el "
         "comportamiento diferencial de quienes omiten información crediticia. Asimismo, el código centinela 999 en "
         "<i>pdays</i> se recodificó en el indicador binario <i>contactado_antes</i>.", "aprende",
         "Decisiones de limpieza ETL")
    mora = tasa_por(df, "mora_credito")
    st.dataframe(mora.rename(columns={"mora_credito": "Crédito en mora", "tasa": "conversión %"}).round(2),
                 hide_index=True, width="stretch")
