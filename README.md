# Analítica Bancaria — ETL, Machine Learning y Dashboards (Python + R)

Proyecto integral de ciencia de datos aplicada a banca sobre el dataset público **UCI Bank Marketing** (**41.176 clientes** contactados por un banco portugués entre 2008 y 2010 para contratar depósitos a plazo fijo).

Incluye el cuaderno reproducible de **ETL y modelado** (`.ipynb`) junto con **dos dashboards interactivos**:
1. **Python (`Streamlit` + `Plotly` + `scikit-learn` + `XGBoost`)**
2. **R (`Shiny` + `bslib` + `plotly` + `ranger`)**

---

## Estructura del proyecto

```text
analitica bancaria/
├── analisis_etl.ipynb              # Cuaderno Jupyter ejecutado: proceso ETL completo, EDA, K-Means y ML
├── .streamlit/config.toml          # Configuración de tema oscuro para Streamlit
├── data/
│   ├── banco_limpio.csv            # Dataset limpio en UTF-8 con 27 variables (salida del ETL)
│   └── raw/                        # Datos originales de UCI Machine Learning Repository
├── python/
│   ├── preparacion_datos.py        # Script ETL de limpieza, traducción y creación de variables
│   ├── utils.py                    # Componentes visuales, tarjetas KPI, notas y plantilla Plotly
│   ├── modelo.py                   # Pipelines ML (Regresión Logística, Random Forest, XGBoost) y K-Means
│   ├── app.py                      # Aplicación multipágina de Streamlit y filtros globales
│   └── paginas/                    # 10 módulos interactivos del dashboard
│       ├── inicio.py               # Panorama, KPIs, desbalance de clases y diccionario de variables
│       ├── exploracion.py          # EDA: numéricas, categóricas, correlaciones y calidad de datos
│       ├── clientes.py             # Perfil demográfico, tablas cruzadas y jerarquía Sunburst
│       ├── campania.py             # Rendimientos decrecientes, estacionalidad, canal y Data Leakage
│       ├── macro.py                # Serie temporal 2008-2010 vs. Euribor, empleo, IPC y confianza
│       ├── segmentacion.py         # Clustering K-Means (método del codo, silueta y radar)
│       ├── modelo_pred.py          # Comparativa ROC, matriz de confusión interactiva, Lift e importancia
│       ├── simulador.py            # Predicción individual en vivo + curvas ICE
│       ├── negocio.py              # Optimización financiera (€) del umbral coste/beneficio
│       └── conclusiones.py         # Hallazgos cuantitativos, recomendaciones y limitaciones
├── R/
│   ├── instalar_paquetes.R         # Instalación automática de paquetes de R desde CRAN
│   └── app.R                       # Dashboard equivalente en R Shiny + Bootstrap 5 (bslib)
├── iniciar_dashboard_python.bat    # Lanzador directo en Windows
└── requirements.txt                # Dependencias de Python
```

---

## Ejecución

### 1. Cuaderno ETL y Análisis (`analisis_etl.ipynb`)
Ábrelo directamente en tu editor o con Jupyter para revisar cada celda ejecutada con sus tablas y gráficos.

### 2. Dashboard en Python (Streamlit)
Haz doble clic en **`iniciar_dashboard_python.bat`** o ejecuta desde la carpeta raíz:

```powershell
python -m streamlit run python/app.py
```

Si ya tenías una pestaña abierta de antes, recárgala (`F5`) o reinicia el proceso para ver los cambios.

### 3. Dashboard en R (Shiny + bslib)
Desde R o RStudio ubicado en la carpeta del proyecto:

```r
source("R/instalar_paquetes.R")
shiny::runApp("R")
```
