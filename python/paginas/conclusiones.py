import streamlit as st

from modelo import entrenar
from utils import caja, cargar_datos, fmt_pct, hero, seccion, tasa_por

df = cargar_datos()
r = entrenar()
tabla = r["tabla"]
mejor = tabla["AUC-ROC"].idxmax()

hero("Conclusiones y recomendaciones", "Síntesis empírica del análisis y lineamientos operativos para campañas bancarias.",
     "Resumen ejecutivo")

prev = tasa_por(df, "resultado_anterior").set_index("resultado_anterior")["tasa"]
cel = tasa_por(df, "tipo_contacto").set_index("tipo_contacto")["tasa"]
trab = tasa_por(df, "trabajo").sort_values("tasa", ascending=False)

c1, c2 = st.columns(2)
with c1:
    seccion("Hallazgos cuantitativos")
    caja(f"La tasa global de suscripción es <b>{fmt_pct(df.suscribio.mean() * 100)}</b>: casi 9 de cada 10 contactos "
         "masivos no generan contratación.", "idea", "1 · Conversión base reducida")
    caja(f"Clientes con contratación previa alcanzan <b>{fmt_pct(prev['Éxito'])}</b> de conversión frente a "
         f"{fmt_pct(prev['Sin campaña previa'])} en clientes sin contacto anterior.", "idea", "2 · Alto retorno de la cartera previa")
    caja("Durante 2009–2010 (Euribor < 1,3%), la tasa de conversión ascendió por encima del 40%, frente a ~5% en 2008.",
         "idea", "3 · Sensibilidad al ciclo macroeconómico")
    caja(f"Los segmentos <b>{trab.iloc[0]['trabajo']}</b> ({fmt_pct(trab.iloc[0]['tasa'])}), "
         f"<b>{trab.iloc[1]['trabajo']}</b> ({fmt_pct(trab.iloc[1]['tasa'])}) y mayores de 65 años (~47%) lideran la respuesta.",
         "idea", "4 · Segmentos demográficos receptivos")
    caja(f"El canal celular convierte <b>{fmt_pct(cel['Celular'])}</b> frente a {fmt_pct(cel['Teléfono fijo'])} en línea fija, "
         "y la conversión cae por debajo del 8% a partir del 5º intento.", "idea", "5 · Efectividad por canal y frecuencia")
with c2:
    seccion("Recomendaciones operativas")
    recs = [
        ("Priorización por propensión", f"Ordenar la base comercial mediante <b>{mejor}</b> (AUC {tabla.loc[mejor, 'AUC-ROC']:.3f}) "
                                        "antes de asignar listas al centro de contacto."),
        ("Tope de intentos por campaña", "Establecer un límite máximo de 3 a 4 llamadas por cliente para contener el CAC."),
        ("Programa de renovación y venta cruzada", "Priorizar de forma diferenciada a clientes con antecedentes positivos."),
        ("Preferencia por canal móvil", "Concentrar la marcación saliente en números celulares verificados."),
        ("Sincronización macroeconómica", "Ajustar metas y volumen de campaña según la evolución de tasas de referencia."),
        ("Corte basado en margen unitario", "Definir el umbral de llamada con la razón coste/beneficio vigente del producto."),
    ]
    for i, (t, d) in enumerate(recs, 1):
        st.markdown(f'<div class="paso"><div class="n">{i}</div><div><b>{t}</b><br>'
                    f'<span style="color:#94A3B8">{d}</span></div></div>', unsafe_allow_html=True)

seccion("Limitaciones metodológicas")
caja("• Los registros corresponden a campañas en Portugal entre <b>2008 y 2010</b>; desplegar en producción actual exige "
     "reentrenar con datos recientes.<br>• Las relaciones observadas reflejan <b>asociación estadística</b>, no causalidad estricta.<br>"
     "• La reducción del volumen mensual en 2009–2010 interactúa con la caída de tipos de interés.<br>"
     "• La validación definitiva del retorno incremental requiere una prueba controlada <b>A/B</b> en campaña real.",
     "alerta", "Consideraciones de alcance")
