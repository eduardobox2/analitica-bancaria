suppressPackageStartupMessages({
  library(shiny); library(bslib); library(plotly)
  library(dplyr); library(tidyr); library(ranger); library(DT)
})

# Resuelve la ruta relativa al CSV procesado tanto si se ejecuta desde la raíz como desde la carpeta R/
ruta <- if (file.exists("../data/banco_limpio.csv")) "../data/banco_limpio.csv" else "data/banco_limpio.csv"
banco <- read.csv(ruta, encoding = "UTF-8", stringsAsFactors = FALSE)
banco$suscribio_txt <- ifelse(banco$suscribio == 1, "Sí", "No")

ORDEN_MES  <- c("Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic")
ORDEN_DIA  <- c("Lun", "Mar", "Mié", "Jue", "Vie")
ORDEN_EDAD <- c("17-25", "26-35", "36-45", "46-55", "56-65", "66+")
ORDEN_EDU  <- c("Sin estudios", "Básica 4 años", "Básica 6 años", "Básica 9 años", "Secundaria",
                "Técnica/Profesional", "Universitaria", "Desconocido")

C_PRIM <- "#2DD4BF"; C_SEC <- "#F59E0B"; C_TER <- "#818CF8"; C_GRIS <- "#475569"; C_ROSA <- "#FB7185"
PALETA <- c(C_PRIM, C_SEC, C_TER, "#F472B6", "#38BDF8", "#A3E635", C_ROSA, "#FCD34D")
COLOR_Y <- c("No" = C_GRIS, "Sí" = C_PRIM)

VARS_NUM <- c("Edad" = "edad", "Duración de la llamada (seg)" = "duracion_seg",
              "Llamadas en la campaña" = "llamadas_campania", "Contactos previos" = "contactos_previos",
              "Euribor 3 meses" = "euribor_3m", "Confianza del consumidor" = "confianza_consumidor",
              "IPC" = "ipc", "Variación del empleo" = "tasa_var_empleo", "Nº empleados" = "num_empleados")
VARS_CAT <- c("Trabajo" = "trabajo", "Estado civil" = "estado_civil", "Educación" = "educacion",
              "Grupo de edad" = "grupo_edad", "Hipoteca" = "hipoteca", "Préstamo personal" = "prestamo_personal",
              "Crédito en mora" = "mora_credito", "Tipo de contacto" = "tipo_contacto", "Mes" = "mes",
              "Día de la semana" = "dia_semana", "Resultado campaña anterior" = "resultado_anterior")
ORDENES <- list(educacion = ORDEN_EDU, grupo_edad = ORDEN_EDAD, mes = ORDEN_MES, dia_semana = ORDEN_DIA)
MACRO_OPC <- c("Euribor 3 meses" = "euribor_3m", "Nº empleados" = "num_empleados",
               "Variación del empleo" = "tasa_var_empleo", "Confianza del consumidor" = "confianza_consumidor",
               "IPC" = "ipc")

# Excluye 'duracion_seg' de los predictores porque solo se conoce tras finalizar la llamada (evita fuga de información)
PRED_NUM <- c("edad", "llamadas_campania", "contactos_previos", "tasa_var_empleo", "ipc",
              "confianza_consumidor", "euribor_3m", "num_empleados")
PRED_CAT <- c("trabajo", "estado_civil", "educacion", "mora_credito", "hipoteca", "prestamo_personal",
              "tipo_contacto", "mes", "dia_semana", "contactado_antes", "resultado_anterior")
PREDICTORES <- c(PRED_NUM, PRED_CAT)

datos_mod <- banco[, c(PREDICTORES, "suscribio")]
for (v in PRED_CAT) datos_mod[[v]] <- factor(datos_mod[[v]])
NIVELES <- lapply(datos_mod[PRED_CAT], levels)

# Genera partición estratificada 75/25 asegurando presencia mínima de niveles infrecuentes en entrenamiento
set.seed(42)
idx_si <- which(datos_mod$suscribio == 1); idx_no <- which(datos_mod$suscribio == 0)
idx_train <- c(sample(idx_si, round(.75 * length(idx_si))), sample(idx_no, round(.75 * length(idx_no))))
for (v in PRED_CAT) for (lv in NIVELES[[v]])
  if (!any(datos_mod[[v]][idx_train] == lv)) idx_train <- c(idx_train, which(datos_mod[[v]] == lv)[1])
train <- datos_mod[idx_train, ]; test <- datos_mod[-idx_train, ]
peso <- ifelse(train$suscribio == 1, sum(train$suscribio == 0) / sum(train$suscribio == 1), 1)

# Ajusta regresión logística ponderada y Random Forest probabilístico sobre el conjunto de entrenamiento
formula_mod <- as.formula(paste("suscribio ~", paste(PREDICTORES, collapse = " + ")))
message("Entrenando modelos predictivos...")
mod_glm <- suppressWarnings(glm(formula_mod, data = train, family = binomial(), weights = peso))
train_rf <- train; train_rf$suscribio <- factor(train_rf$suscribio, levels = c(0, 1))
mod_rf <- ranger(formula_mod, data = train_rf, num.trees = 300, max.depth = 12, min.node.size = 5,
                 probability = TRUE, case.weights = peso, importance = "permutation", seed = 42)

predecir <- function(modelo, nd) {
  if (inherits(modelo, "ranger")) predict(modelo, nd)$predictions[, "1"]
  else as.numeric(predict(modelo, nd, type = "response"))
}
MODELOS <- list("Regresión Logística" = mod_glm, "Random Forest" = mod_rf)
PROBS <- lapply(MODELOS, predecir, nd = test)
Y_TEST <- test$suscribio

# Calcula AUC-ROC exacto mediante el estadístico de rangos de Mann-Whitney
auc <- function(y, p) {
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
roc_df <- function(y, p) {
  u <- sort(unique(c(0, quantile(p, seq(0, 1, .005)), 1)), decreasing = TRUE)
  data.frame(fpr = sapply(u, function(t) mean(p[y == 0] >= t)), tpr = sapply(u, function(t) mean(p[y == 1] >= t)))
}
metricas <- function(y, p, u = 0.5) {
  pred <- as.integer(p >= u)
  tp <- sum(pred == 1 & y == 1); fp <- sum(pred == 1 & y == 0); fn <- sum(pred == 0 & y == 1); tn <- sum(pred == 0 & y == 0)
  prec <- ifelse(tp + fp == 0, 0, tp / (tp + fp)); rec <- tp / (tp + fn)
  list(AUC = auc(y, p), Exactitud = (tp + tn) / length(y), Precision = prec, Recall = rec,
       F1 = ifelse(prec + rec == 0, 0, 2 * prec * rec / (prec + rec)), tp = tp, fp = fp, fn = fn, tn = tn)
}
TABLA_MET <- do.call(rbind, lapply(names(MODELOS), function(n) {
  m <- metricas(Y_TEST, PROBS[[n]])
  data.frame(Modelo = n, `AUC-ROC` = m$AUC, Exactitud = m$Exactitud, Precisión = m$Precision,
             Sensibilidad = m$Recall, F1 = m$F1, check.names = FALSE)
}))
MEJOR <- TABLA_MET$Modelo[which.max(TABLA_MET$`AUC-ROC`)]

ESCENARIOS <- list(
  "Expansión (2008, Euribor ~4,96%)" = list(tasa_var_empleo = 1.4, ipc = 93.918, confianza_consumidor = -41.8,
                                            euribor_3m = 4.958, num_empleados = 5228.1),
  "Recesión (2009, Euribor ~1,29%)" = list(tasa_var_empleo = -1.8, ipc = 92.893, confianza_consumidor = -46.2,
                                           euribor_3m = 1.291, num_empleados = 5099.1),
  "Tasas mínimas (2010, ~0,85%)" = list(tasa_var_empleo = -1.7, ipc = 94.055, confianza_consumidor = -39.8,
                                        euribor_3m = 0.846, num_empleados = 4991.6))

tasa_por <- function(df, col) {
  t <- df |> group_by(.data[[col]]) |>
    summarise(clientes = n(), suscritos = sum(suscribio), tasa = mean(suscribio) * 100, .groups = "drop")
  names(t)[1] <- "cat"
  if (!is.null(ORDENES[[col]])) t$cat <- factor(t$cat, levels = intersect(ORDENES[[col]], t$cat))
  t
}
pct <- function(x, d = 1) paste0(formatC(x, format = "f", digits = d, decimal.mark = ","), "%")
num <- function(x) formatC(round(x), format = "d", big.mark = ".")

# Fusiona recursivamente la configuración visual oscura base con los ejes particulares de cada gráfico
tema <- function(p, ...) {
  base <- list(paper_bgcolor = "rgba(0,0,0,0)", plot_bgcolor = "rgba(0,0,0,0)",
               font = list(color = "#CBD5E1", family = "Inter, Segoe UI, sans-serif"),
               xaxis = list(gridcolor = "rgba(148,163,184,0.12)", zerolinecolor = "rgba(148,163,184,0.2)"),
               yaxis = list(gridcolor = "rgba(148,163,184,0.12)", zerolinecolor = "rgba(148,163,184,0.2)"),
               legend = list(orientation = "h", y = 1.1, bgcolor = "rgba(0,0,0,0)"),
               hoverlabel = list(bgcolor = "#111B2E", bordercolor = C_PRIM),
               margin = list(l = 10, r = 10, t = 50, b = 10))
  args <- modifyList(base, list(...))
  do.call(layout, c(list(p), args)) |> config(displaylogo = FALSE)
}
caja <- function(texto, tipo = "idea", titulo = NULL) {
  t <- if (is.null(titulo)) c(idea = "Hallazgo", aprende = "Nota metodológica", alerta = "Atención")[[tipo]] else titulo
  div(class = paste("caja", tipo), span(class = "t", t), HTML(texto))
}
hero <- function(titulo, sub, tag = "") {
  div(class = "hero", if (nzchar(tag)) span(class = "tag", tag), h1(titulo), p(sub))
}
vbox <- function(titulo, valor, sub = NULL, tema_color = "primary") {
  value_box(title = titulo, value = valor, p(sub), theme = tema_color)
}

CSS <- "
.hero{padding:1.6rem 2rem;border-radius:20px;margin-bottom:1rem;
 background:radial-gradient(1200px 300px at 10% -20%,rgba(45,212,191,.35),transparent 60%),
 radial-gradient(800px 300px at 100% 0%,rgba(129,140,248,.30),transparent 60%),linear-gradient(135deg,#111B2E,#0F172A);
 border:1px solid rgba(148,163,184,.15)}
.hero h1{margin:0;font-size:2rem;color:#F8FAFC;font-weight:700;letter-spacing:-.02em}
.hero p{margin:.4rem 0 0;color:#94A3B8}
.hero .tag{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.75rem;background:rgba(45,212,191,.15);
 color:#5EEAD4;border:1px solid rgba(45,212,191,.35);margin-bottom:.5rem}
.caja{border-radius:14px;padding:.9rem 1.1rem;margin:.4rem 0 .9rem;font-size:.95rem;line-height:1.5}
.caja b{color:#F8FAFC}.caja .t{font-weight:700;display:block;margin-bottom:.2rem;text-transform:uppercase;font-size:.78rem;letter-spacing:.05em}
.caja.idea{background:rgba(45,212,191,.08);border-left:4px solid #2DD4BF}
.caja.aprende{background:rgba(129,140,248,.10);border-left:4px solid #818CF8}
.caja.alerta{background:rgba(245,158,11,.10);border-left:4px solid #F59E0B}
.card{background:#111B2E;border:1px solid rgba(148,163,184,.14);border-radius:16px}
.bslib-value-box{border-radius:16px!important}
.paso{display:flex;gap:.8rem;align-items:flex-start;margin:.5rem 0}
.paso .n{min-width:28px;height:28px;border-radius:50%;background:#2DD4BF;color:#0B1220;font-weight:800;font-size:.85rem;
 display:flex;align-items:center;justify-content:center}
.sidebar{background:linear-gradient(180deg,#0F1B33,#0B1220)!important}
"

tema_bs <- bs_theme(version = 5, bg = "#0B1220", fg = "#E5ECF6", primary = C_PRIM, secondary = C_TER,
                    success = C_PRIM, warning = C_SEC, danger = C_ROSA, info = "#38BDF8",
                    base_font = font_collection(font_google("Inter", local = FALSE), "Segoe UI", "sans-serif"),
                    "card-bg" = "#111B2E", "border-radius" = "14px")

paso <- function(i, titulo, texto) div(class = "paso", div(class = "n", i), div(tags$b(titulo), " — ", HTML(texto)))
tarjeta <- function(titulo, ..., alto = NULL) card(full_screen = TRUE, height = alto, card_header(titulo), card_body(...))

filtros <- sidebar(
  width = 280, title = "Filtros globales",
  p(class = "text-muted small", "Afectan al análisis descriptivo. El modelo predictivo utiliza la base completa."),
  checkboxGroupInput("f_anio", "Año", choices = sort(unique(banco$anio)), selected = sort(unique(banco$anio)), inline = TRUE),
  sliderInput("f_edad", "Edad", min(banco$edad), max(banco$edad), range(banco$edad)),
  checkboxGroupInput("f_contacto", "Tipo de contacto", c("Celular", "Teléfono fijo"), c("Celular", "Teléfono fijo")),
  selectizeInput("f_trabajo", "Trabajo", sort(unique(banco$trabajo)), multiple = TRUE, options = list(placeholder = "Todos")),
  uiOutput("n_sel"),
  hr(), p(class = "small text-muted", "Fuente: Bank Marketing (UCI) — banco portugués, 2008-2010.")
)

ui <- page_navbar(
  title = tags$span("Analítica Bancaria"), theme = tema_bs, sidebar = filtros, fillable = FALSE,
  header = tags$head(tags$style(HTML(CSS))),

  nav_panel("Inicio",
    hero("Analítica Bancaria: ¿quién contratará un depósito?",
         "Análisis integral de 41.176 llamadas de marketing bancario: exploración, patrones, segmentación y Machine Learning.",
         "Data Science · Banca · Marketing"),
    uiOutput("kpis_inicio"),
    layout_columns(col_widths = c(7, 5),
      tarjeta("El problema de negocio",
        HTML("<p>Un banco portugués realizó campañas de <b>telemarketing</b> para colocar un <b>depósito a plazo fijo</b>.
        Cada llamada implica costo operativo y la mayoría de contactos rechaza la oferta.</p>
        <blockquote class='blockquote' style='border-left:4px solid #2DD4BF;padding-left:1rem'>
        ¿Podemos estimar quién va a contratar <i>antes</i> de llamar para priorizar recursos?</blockquote>"),
        h5("Cómo recorrer el dashboard"),
        paso(1, "Exploración", "variables, distribuciones, correlaciones y calidad de datos."),
        paso(2, "Clientes · Campaña · Economía", "evaluación por perfil, llamadas y ciclo económico."),
        paso(3, "Segmentación", "agrupación no supervisada de clientes con K-Means."),
        paso(4, "Modelo", "entrenamiento, comparación y evaluación fuera de muestra."),
        paso(5, "Simulador y Negocio", "predicción individual en vivo y cálculo del beneficio neto.")),
      tarjeta("La variable objetivo", plotlyOutput("dona", height = 300),
        caja("Las clases están <b>desbalanceadas</b>: predecir siempre “No” daría ~88,7% de exactitud sin captar contratos.
              Por ello evaluamos con <b>AUC-ROC</b>, <b>precisión</b> y <b>sensibilidad</b>.", "aprende", "Desbalance de clases"))),
    tarjeta("Muestra de los datos", DTOutput("tabla_datos"))
  ),

  nav_panel("Exploración",
    hero("Exploración de datos (EDA)", "Inspección de distribuciones, asimetría, valores atípicos y correlaciones.", "Paso 1"),
    navset_card_tab(
      nav_panel("Numéricas",
        layout_columns(col_widths = c(3, 9),
          div(selectInput("num_var", "Variable", VARS_NUM),
              input_switch("num_sep", "Separar por Sí / No", TRUE),
              sliderInput("num_bins", "Nº de barras", 10, 100, 40),
              tableOutput("num_stats")),
          div(plotlyOutput("num_hist", height = 380), plotlyOutput("num_box", height = 160))),
        uiOutput("num_texto"),
        caja("<b>Histograma</b>: frecuencia por intervalo. <b>Diagrama de caja</b>: delimita Q1 y Q3, mediana y atípicos
              más allá de 1,5 × IQR.", "aprende")),
      nav_panel("Categóricas",
        layout_columns(col_widths = c(3, 9),
          div(selectInput("cat_var", "Variable", VARS_CAT),
              radioButtons("cat_orden", "Ordenar por", c("Conversión", "Nº de clientes", "Natural"))),
          plotlyOutput("cat_plot", height = 430)),
        uiOutput("cat_texto"),
        caja("Las <b>barras</b> indican tamaño muestral y la <b>línea</b> el porcentaje de conversión frente a la media global.", "aprende")),
      nav_panel("Correlaciones",
        layout_columns(col_widths = c(8, 4),
          plotlyOutput("corr_plot", height = 520),
          div(radioButtons("corr_met", "Método", c("Pearson" = "pearson", "Spearman" = "spearman"), inline = TRUE),
              caja("La <b>correlación</b> (−1 a +1) cuantifica asociación lineal o monótona, no causalidad.", "aprende"),
              caja("Los indicadores macroeconómicos presentan alta correlación mutua (>0,90, <b>multicolinealidad</b>)."))))
    )
  ),

  nav_panel("Clientes",
    hero("Perfil de clientes", "Conversión según ocupación, edad, educación y productos previos.", "Paso 2"),
    layout_columns(col_widths = c(6, 6),
      tarjeta("Conversión por trabajo", plotlyOutput("cli_trabajo", height = 420)),
      tarjeta("Conversión por edad (tamaño = clientes)", plotlyOutput("cli_edad", height = 420))),
    caja("<b>Estudiante</b> y <b>Jubilado</b> lideran la conversión. La edad exhibe patrón en <b>U</b>: extremos etarios
          superan ampliamente al tramo de 30 a 55 años."),
    tarjeta("Cruce bivariado de características",
      layout_columns(col_widths = c(4, 4, 4),
        selectInput("hm_f", "Filas", VARS_CAT[c(4, 2, 3, 5, 6, 1, 8)], "grupo_edad"),
        selectInput("hm_c", "Columnas", VARS_CAT[c(4, 2, 3, 5, 6, 1, 8)], "estado_civil"),
        radioButtons("hm_m", "Mostrar", c("Conversión (%)", "Nº de clientes"), inline = TRUE)),
      plotlyOutput("cli_heat", height = 400),
      caja("La tabla cruzada expone interacciones entre atributos; verifica el conteo para evitar conclusiones sobre muestras mínimas.", "aprende"))
  ),

  nav_panel("Campaña",
    hero("Campaña y llamadas", "Frecuencia óptima de intentos, estacionalidad, canal e historial.", "Paso 3"),
    uiOutput("kpis_campania"),
    tarjeta("Rendimientos decrecientes según número de llamadas",
      sliderInput("camp_tope", "Agrupar cola superior en N llamadas", 5, 30, 15, width = "320px"),
      plotlyOutput("camp_llamadas", height = 380),
      caja("En la 1ª llamada convierte ~13,0%, en la 5ª ~7,5% y continúa descendiendo; conviene limitar reintentos a 3–4.")),
    layout_columns(col_widths = c(6, 6),
      tarjeta("Volumen y conversión por mes", plotlyOutput("camp_mes", height = 340)),
      tarjeta("Resultado de la campaña anterior", plotlyOutput("camp_prev", height = 340))),
    caja("<b>Mayo</b> concentra el mayor volumen y la menor conversión (6,4%); un éxito previo eleva la tasa a <b>65,1%</b>."),
    tarjeta("Duración de la llamada y exclusión por fuga de información",
      plotlyOutput("camp_dur", height = 320),
      caja("La duración solo se conoce al concluir la llamada. Incluirla en el modelo genera <b>data leakage</b>; por ello se excluye.", "alerta", "Data leakage"))
  ),

  nav_panel("Economía",
    hero("Contexto económico", "Evolución mensual 2008–2010 frente a indicadores de la zona euro.", "Paso 4"),
    radioButtons("mac_var", "Indicador", MACRO_OPC, inline = TRUE),
    tarjeta("Evolución mensual: conversión, indicador y volumen",
      plotlyOutput("mac_serie", height = 400), plotlyOutput("mac_vol", height = 180)),
    layout_columns(col_widths = c(6, 6),
      caja("Con la caída del <b>Euribor 3M</b> de ~4,9% a <1,0%, la conversión subió de ~5% a ~50% junto con campañas más selectivas."),
      caja("El tiempo actúa como <b>variable de confusión</b> sobre las tasas de interés y la estrategia comercial.", "aprende"))
  ),

  nav_panel("Segmentación",
    hero("Segmentación (K-Means)", "Partición no supervisada de clientes según similitud estandarizada.", "Paso 5"),
    layout_columns(col_widths = c(3, 9),
      div(checkboxGroupInput("km_vars", "Variables", VARS_NUM[c(1, 3, 4, 5, 6, 2)],
                             c("edad", "llamadas_campania", "contactos_previos", "euribor_3m")),
          sliderInput("km_k", "Número de grupos (k)", 2, 8, 4),
          caja("K-Means agrupa observaciones minimizando la varianza interna tras estandarizar a media 0 y desvío 1.", "aprende")),
      div(layout_columns(col_widths = c(5, 7),
            tarjeta("Método del codo", plotlyOutput("km_codo", height = 260)),
            tarjeta("Conversión por grupo", plotlyOutput("km_conv", height = 260))),
          tarjeta("Perfil normalizado de cada grupo (radar)", plotlyOutput("km_radar", height = 380)),
          DTOutput("km_tabla")))
  ),

  nav_panel("Modelo",
    hero("Modelo predictivo", "Comparación fuera de muestra entre Regresión Logística y Random Forest.", "Paso 6"),
    accordion(open = FALSE, accordion_panel("Metodología de entrenamiento",
      paso(1, "Predictores", "8 numéricos + 11 categóricos; se excluye <b>duracion_seg</b>."),
      paso(2, "Partición", "75% entrenamiento y 25% prueba con muestreo estratificado."),
      paso(3, "Ponderación", "ajuste por pesos inversos a la frecuencia de clase."),
      paso(4, "Validación", "evaluación exclusiva sobre el 25% de prueba."))),
    layout_columns(col_widths = c(7, 5),
      tarjeta("Curva ROC", plotlyOutput("mod_roc", height = 380)),
      div(tableOutput("mod_tabla"),
          caja("<b>AUC-ROC</b>: probabilidad de ordenar correctamente un suscriptor real por encima de un no suscriptor.", "aprende"))),
    tarjeta("Sensibilidad al umbral de decisión",
      layout_columns(col_widths = c(3, 9),
        div(selectInput("mod_sel", "Modelo", names(MODELOS), MEJOR),
            sliderInput("mod_umbral", "Clasificar como Sí si probabilidad >=", 0.05, 0.95, 0.5, 0.01),
            caja("Reducir el umbral aumenta la sensibilidad a cambio de menor precisión por llamada.", "aprende")),
        div(uiOutput("mod_kpis"),
            layout_columns(col_widths = c(6, 6), plotlyOutput("mod_conf", height = 300), plotlyOutput("mod_dist", height = 300))))),
    layout_columns(col_widths = c(6, 6),
      tarjeta("Importancia por permutación (Random Forest)", plotlyOutput("mod_imp", height = 450),
              caja("Cuantifica la pérdida de desempeño al desordenar aleatoriamente cada variable.", "aprende")),
      tarjeta("Curva de ganancia acumulada", plotlyOutput("mod_gain", height = 450),
              caja("Mide el porcentaje de contratos captados al contactar únicamente a la fracción mejor puntuada.", "aprende")))
  ),

  nav_panel("Simulador",
    hero("Simulador de cliente", "Estimación individual de probabilidad y análisis de sensibilidad marginal.", "Paso 7"),
    layout_columns(col_widths = c(5, 7),
      card(card_header("Atributos del cliente"), card_body(
        layout_columns(col_widths = c(6, 6),
          sliderInput("s_edad", "Edad", 18, 95, 35),
          selectInput("s_trabajo", "Trabajo", NIVELES$trabajo, "Administrativo"),
          selectInput("s_civil", "Estado civil", NIVELES$estado_civil, "Casado"),
          selectInput("s_edu", "Educación", NIVELES$educacion, "Universitaria"),
          radioButtons("s_hip", "Hipoteca", c("No", "Sí", "Desconocido"), inline = TRUE),
          radioButtons("s_pres", "Préstamo", c("No", "Sí", "Desconocido"), inline = TRUE),
          radioButtons("s_mora", "Mora", c("No", "Desconocido", "Sí"), inline = TRUE),
          radioButtons("s_cont", "Contacto", c("Celular", "Teléfono fijo"), inline = TRUE),
          selectInput("s_mes", "Mes", ORDEN_MES, "May"),
          selectInput("s_dia", "Día", ORDEN_DIA, "Jue"),
          numericInput("s_llam", "Llamadas en campaña", 1, 1, 40),
          selectInput("s_prev", "Campaña anterior", c("Sin campaña previa", "Fracaso", "Éxito"))),
        radioButtons("s_esc", "Escenario económico", names(ESCENARIOS), names(ESCENARIOS)[2]),
        selectInput("s_mod", "Modelo", names(MODELOS), MEJOR))),
      div(card(card_body(plotlyOutput("s_gauge", height = 300), uiOutput("s_msg"))),
          card(card_header("Sensibilidad marginal (curva ICE)"), card_body(
            radioButtons("s_var", NULL, c("Edad" = "edad", "Llamadas" = "llamadas_campania", "Euribor" = "euribor_3m",
                                          "Mes" = "mes", "Trabajo" = "trabajo"), inline = TRUE),
            plotlyOutput("s_ice", height = 300),
            caja("Evalúa cómo varía la probabilidad predicha al alterar un único predictor manteniendo fijos los demás.", "aprende")))))
  ),

  nav_panel("Negocio",
    hero("Impacto en el negocio", "Optimización del umbral de llamada según costo unitario y margen por contrato.", "Paso 8"),
    layout_columns(col_widths = c(3, 3, 3, 3),
      numericInput("n_coste", "Coste por llamada (€)", 8, 1, 100, 0.5),
      numericInput("n_ingreso", "Beneficio por contrato (€)", 120, 10, 2000, 10),
      numericInput("n_escala", "Clientes en campaña", 50000, 1000, 1e6, 1000),
      selectInput("n_mod", "Modelo", names(MODELOS), MEJOR)),
    uiOutput("n_kpis"),
    tarjeta("Beneficio neto según el umbral", plotlyOutput("n_curva", height = 420)),
    uiOutput("n_texto"),
    caja("<b>Punto de equilibrio teórico</b> = coste / beneficio. El umbral óptimo maximiza el margen neto total.", "aprende")
  ),

  nav_panel("Conclusiones",
    hero("Conclusiones y recomendaciones", "Síntesis cuantitativa y acciones comerciales.", "Resumen ejecutivo"),
    layout_columns(col_widths = c(6, 6),
      div(h4("Hallazgos"),
          caja("La conversión base es 11,3%: casi 9 de cada 10 llamadas sin filtro no cierran contrato.", "idea", "1 · Conversión base"),
          caja("Con contratación previa la conversión alcanza 65,1% frente a 8,8% sin contacto previo.", "idea", "2 · Historial previo"),
          caja("Con Euribor bajo (2009-2010) la conversión superó el 40% frente a ~5% en 2008.", "idea", "3 · Ciclo económico"),
          caja("Estudiantes, jubilados y mayores de 65 años lideran la tasa de aceptación.", "idea", "4 · Perfil demográfico"),
          caja("Celular convierte 14,7% vs 5,2% en fijo; a partir del 5º intento cae por debajo de 8%.", "idea", "5 · Canal y frecuencia")),
      div(h4("Recomendaciones"),
          paso(1, "Priorizar por propensión", "ordenar las listas comerciales según probabilidad estimada."),
          paso(2, "Limitar reintentos", "fijar máximo de 3 a 4 llamadas por cliente."),
          paso(3, "Fidelización", "diseñar campañas específicas para clientes con éxito previo."),
          paso(4, "Canal móvil", "priorizar marcación a números celulares."),
          paso(5, "Sincronización macro", "ajustar volumen comercial al entorno de tasas."),
          paso(6, "Umbral económico", "definir el corte con la relación coste/beneficio real."),
          caja("Datos de 2008-2010 en Portugal; relaciones observacionales; validar en producción mediante test <b>A/B</b>.",
               "alerta", "Limitaciones")))
  ),
  nav_spacer(),
  nav_item(tags$a("UCI Bank Marketing", href = "https://archive.ics.uci.edu/dataset/222/bank+marketing",
                  target = "_blank", class = "nav-link"))
)

server <- function(input, output, session) {

  df <- reactive({
    d <- banco |> filter(anio %in% input$f_anio, between(edad, input$f_edad[1], input$f_edad[2]),
                         tipo_contacto %in% input$f_contacto)
    if (length(input$f_trabajo)) d <- d |> filter(trabajo %in% input$f_trabajo)
    validate(need(nrow(d) > 0, "Los filtros no dejan ningún cliente. Amplía la selección."))
    d
  })
  output$n_sel <- renderUI({
    n <- nrow(banco |> filter(anio %in% input$f_anio, between(edad, input$f_edad[1], input$f_edad[2]),
                              tipo_contacto %in% input$f_contacto,
                              if (length(input$f_trabajo)) trabajo %in% input$f_trabajo else TRUE))
    div(class = "small", tags$b(num(n)), sprintf(" clientes seleccionados (%.0f%%)", n / nrow(banco) * 100))
  })

  output$kpis_inicio <- renderUI({
    d <- df(); t <- mean(d$suscribio) * 100
    layout_columns(col_widths = c(3, 3, 3, 3),
      vbox("Clientes contactados", num(nrow(d)), "registros analizados"),
      vbox("Contrataron", num(sum(d$suscribio)), "depósitos a plazo", "success"),
      vbox("Tasa de conversión", pct(t), sprintf("aprox. 1 de cada %d", round(100 / max(t, 0.1))), "secondary"),
      vbox("Llamadas totales", num(sum(d$llamadas_campania)), sprintf("%.1f por cliente", mean(d$llamadas_campania)), "warning"))
  })
  output$dona <- renderPlotly({
    t <- df() |> count(suscribio_txt)
    plot_ly(t, labels = ~suscribio_txt, values = ~n, type = "pie", hole = .62, sort = FALSE,
            marker = list(colors = unname(COLOR_Y[t$suscribio_txt])), textinfo = "percent+label") |>
      tema(showlegend = FALSE, annotations = list(text = paste0("<b>", pct(mean(df()$suscribio) * 100), "</b><br>dijo sí"),
                                                  showarrow = FALSE, font = list(size = 20)))
  })
  output$tabla_datos <- renderDT({
    datatable(head(df()[, 1:23], 500), options = list(pageLength = 8, scrollX = TRUE, dom = "ftip"),
              rownames = FALSE, class = "compact stripe")
  })

  output$num_hist <- renderPlotly({
    v <- input$num_var; d <- df(); nm <- names(VARS_NUM)[VARS_NUM == v]
    p <- if (input$num_sep) {
      plot_ly(x = d[[v]], color = d$suscribio_txt, colors = COLOR_Y, type = "histogram",
              nbinsx = input$num_bins, opacity = .75) |> layout(barmode = "overlay")
    } else plot_ly(x = d[[v]], type = "histogram", nbinsx = input$num_bins, marker = list(color = C_PRIM))
    p |> tema(title = paste("Distribución de", tolower(nm)), xaxis = list(title = nm), yaxis = list(title = "Clientes"))
  })
  output$num_box <- renderPlotly({
    d <- df(); v <- input$num_var
    plot_ly(x = d[[v]], y = d$suscribio_txt, color = d$suscribio_txt, colors = COLOR_Y, type = "box",
            orientation = "h") |> tema(showlegend = FALSE, xaxis = list(title = ""), yaxis = list(title = ""))
  })
  output$num_stats <- renderTable({
    s <- df()[[input$num_var]]
    data.frame(Estadístico = c("n", "media", "desv. típica", "mínimo", "Q1", "mediana", "Q3", "máximo"),
               Valor = c(length(s), mean(s), sd(s), min(s), quantile(s, c(.25, .5, .75)), max(s)))
  }, digits = 2)
  output$num_texto <- renderUI({
    d <- df(); s <- d[[input$num_var]]; q <- quantile(s, c(.25, .75)); iqr <- diff(q)
    asim <- mean((s - mean(s))^3) / sd(s)^3
    forma <- if (abs(asim) < .5) "simétrica" else if (asim > 0) "sesgada a la derecha" else "sesgada a la izquierda"
    caja(sprintf("La distribución es <b>%s</b> (asimetría = %.2f). Se detectan <b>%s</b> valores atípicos (1,5 × IQR).
                  Media en <b>Sí</b>: %.2f · <b>No</b>: %.2f.", forma, asim,
                 num(sum(s < q[1] - 1.5 * iqr | s > q[2] + 1.5 * iqr)),
                 mean(s[d$suscribio == 1]), mean(s[d$suscribio == 0])))
  })
  tabla_cat <- reactive({
    t <- tasa_por(df(), input$cat_var)
    t <- switch(input$cat_orden, "Conversión" = arrange(t, desc(tasa)), "Nº de clientes" = arrange(t, desc(clientes)), arrange(t, cat))
    t$cat <- factor(as.character(t$cat), levels = as.character(t$cat)); t
  })
  output$cat_plot <- renderPlotly({
    t <- tabla_cat(); media <- mean(df()$suscribio) * 100
    plot_ly(t, x = ~cat) |>
      add_bars(y = ~clientes, name = "Nº de clientes", marker = list(color = "rgba(129,140,248,.55)")) |>
      add_trace(y = ~tasa, name = "Conversión (%)", yaxis = "y2", type = "scatter", mode = "lines+markers+text",
                text = ~pct(tasa), textposition = "top center", line = list(color = C_PRIM, width = 3), marker = list(size = 10)) |>
      tema(xaxis = list(title = ""), yaxis = list(title = "Clientes"),
           yaxis2 = list(title = "Conversión (%)", overlaying = "y", side = "right", showgrid = FALSE, rangemode = "tozero"),
           shapes = list(list(type = "line", xref = "paper", x0 = 0, x1 = 1, yref = "y2", y0 = media, y1 = media,
                              line = list(dash = "dot", color = C_SEC))))
  })
  output$cat_texto <- renderUI({
    t <- tabla_cat(); a <- t[which.max(t$tasa), ]; b <- t[which.min(t$tasa), ]
    caja(sprintf("Mayor conversión: <b>%s</b> (%s, %s clientes). Menor: <b>%s</b> (%s).",
                 a$cat, pct(a$tasa), num(a$clientes), b$cat, pct(b$tasa)))
  })
  output$corr_plot <- renderPlotly({
    m <- cor(df()[, c(unname(VARS_NUM), "suscribio")], method = input$corr_met)
    et <- c(names(VARS_NUM), "Suscribió"); m[upper.tri(m)] <- NA
    plot_ly(x = et, y = et, z = m, type = "heatmap", colorscale = "RdBu", reversescale = TRUE, zmin = -1, zmax = 1,
            text = ifelse(is.na(m), "", sprintf("%.2f", m)), texttemplate = "%{text}") |>
      tema(yaxis = list(autorange = "reversed"), title = "Matriz de correlación")
  })

  output$cli_trabajo <- renderPlotly({
    t <- tasa_por(df(), "trabajo") |> arrange(tasa); t$cat <- factor(t$cat, levels = t$cat)
    plot_ly(t, x = ~tasa, y = ~cat, type = "bar", orientation = "h", text = ~pct(tasa), textposition = "outside",
            marker = list(color = ~tasa, colorscale = "Teal"),
            hovertemplate = "%{y}<br>%{x:.1f}%<extra></extra>") |>
      tema(xaxis = list(title = "Conversión (%)"), yaxis = list(title = ""))
  })
  output$cli_edad <- renderPlotly({
    t <- df() |> group_by(edad) |> summarise(tasa = mean(suscribio) * 100, n = n()) |> filter(n >= 30)
    plot_ly(t, x = ~edad, y = ~tasa, size = ~n, type = "scatter", mode = "markers", sizes = c(5, 40),
            marker = list(color = ~tasa, colorscale = "Teal", line = list(width = 0)),
            hovertemplate = "Edad %{x}<br>%{y:.1f}%<extra></extra>") |>
      tema(xaxis = list(title = "Edad"), yaxis = list(title = "Conversión (%)"))
  })
  output$cli_heat <- renderPlotly({
    validate(need(input$hm_f != input$hm_c, "Selecciona dos variables distintas."))
    conv <- input$hm_m == "Conversión (%)"
    t <- df() |> group_by(f = .data[[input$hm_f]], c = .data[[input$hm_c]]) |>
      summarise(v = if (conv) mean(suscribio) * 100 else n(), .groups = "drop") |>
      pivot_wider(names_from = c, values_from = v)
    fil <- t$f; z <- as.matrix(t[, -1])
    if (!is.null(ORDENES[[input$hm_f]])) { o <- match(intersect(ORDENES[[input$hm_f]], fil), fil); fil <- fil[o]; z <- z[o, , drop = FALSE] }
    plot_ly(x = colnames(z), y = fil, z = z, type = "heatmap", colorscale = "Teal",
            text = round(z, 1), texttemplate = "%{text}") |> tema()
  })

  output$kpis_campania <- renderUI({
    d <- df(); prev <- tasa_por(d, "resultado_anterior")
    layout_columns(col_widths = c(3, 3, 3, 3),
      vbox("Conversión celular", pct(mean(d$suscribio[d$tipo_contacto == "Celular"]) * 100), "canal móvil"),
      vbox("Conversión fijo", pct(mean(d$suscribio[d$tipo_contacto == "Teléfono fijo"]) * 100), "línea fija", "secondary"),
      vbox("Con éxito en campaña previa", pct(prev$tasa[prev$cat == "Éxito"]), "segmento fidelizado", "success"),
      vbox("Clientes con >5 llamadas", pct(mean(d$llamadas_campania > 5) * 100), NULL, "warning"))
  })
  output$camp_llamadas <- renderPlotly({
    t <- df() |> mutate(ll = pmin(llamadas_campania, input$camp_tope)) |> group_by(ll) |>
      summarise(tasa = mean(suscribio) * 100, n = n())
    plot_ly(t, x = ~ll) |> add_bars(y = ~n, name = "Clientes", marker = list(color = "rgba(129,140,248,.5)")) |>
      add_trace(y = ~tasa, name = "Conversión (%)", yaxis = "y2", type = "scatter", mode = "lines+markers",
                line = list(color = C_PRIM, width = 3), marker = list(size = 9)) |>
      tema(xaxis = list(title = "Nº de llamadas", dtick = 1), yaxis = list(title = "Clientes"),
           yaxis2 = list(title = "Conversión (%)", overlaying = "y", side = "right", showgrid = FALSE, rangemode = "tozero"))
  })
  output$camp_mes <- renderPlotly({
    t <- tasa_por(df(), "mes") |> arrange(cat)
    plot_ly(t, x = ~cat) |> add_bars(y = ~clientes, name = "Clientes", marker = list(color = "rgba(129,140,248,.5)")) |>
      add_trace(y = ~tasa, name = "Conversión (%)", yaxis = "y2", type = "scatter", mode = "lines+markers",
                line = list(color = C_PRIM, width = 3)) |>
      tema(xaxis = list(title = ""), yaxis2 = list(overlaying = "y", side = "right", showgrid = FALSE, title = "%"))
  })
  output$camp_prev <- renderPlotly({
    t <- tasa_por(df(), "resultado_anterior")
    plot_ly(t, x = ~cat, y = ~tasa, type = "bar", text = ~pct(tasa), textposition = "outside",
            marker = list(color = unname(c("Éxito" = C_PRIM, "Fracaso" = C_SEC, "Sin campaña previa" = C_GRIS)[as.character(t$cat)]))) |>
      tema(xaxis = list(title = ""), yaxis = list(title = "Conversión (%)"))
  })
  output$camp_dur <- renderPlotly({
    t <- df() |> mutate(m = pmin(duracion_seg %/% 60, 20)) |> group_by(m) |> summarise(tasa = mean(suscribio) * 100)
    plot_ly(t, x = ~m, y = ~tasa, type = "scatter", mode = "lines", fill = "tozeroy",
            line = list(color = C_PRIM, width = 3), fillcolor = "rgba(45,212,191,.25)") |>
      tema(xaxis = list(title = "Duración (minutos, 20 = 20+)"), yaxis = list(title = "Conversión (%)"))
  })

  mac_t <- reactive({
    v <- input$mac_var
    df() |> group_by(periodo) |> summarise(tasa = mean(suscribio) * 100, n = n(), ind = mean(.data[[v]])) |>
      mutate(fecha = as.Date(paste0(periodo, "-01")))
  })
  output$mac_serie <- renderPlotly({
    t <- mac_t(); nm <- names(which(MACRO_OPC == input$mac_var))
    plot_ly(t, x = ~fecha) |>
      add_trace(y = ~tasa, name = "Conversión (%)", type = "scatter", mode = "lines+markers", line = list(color = C_PRIM, width = 3)) |>
      add_trace(y = ~ind, name = nm, yaxis = "y2", type = "scatter", mode = "lines",
                line = list(color = C_SEC, width = 3, dash = "dot")) |>
      tema(hovermode = "x unified", xaxis = list(title = ""), yaxis = list(title = "Conversión (%)"),
           yaxis2 = list(overlaying = "y", side = "right", showgrid = FALSE, title = nm))
  })
  output$mac_vol <- renderPlotly({
    plot_ly(mac_t(), x = ~fecha, y = ~n, type = "bar", marker = list(color = C_TER, opacity = .6),
            hovertemplate = "%{x|%b %Y}: %{y:,} llamadas<extra></extra>") |>
      tema(xaxis = list(title = ""), yaxis = list(title = "Clientes llamados"))
  })

  km <- reactive({
    validate(need(length(input$km_vars) >= 2, "Selecciona al menos 2 variables."))
    d <- df(); X <- scale(d[, input$km_vars])
    set.seed(42)
    inercias <- sapply(2:8, function(k) kmeans(X, k, nstart = 3, iter.max = 50)$tot.withinss)
    cl <- kmeans(X, input$km_k, nstart = 10, iter.max = 50)
    d$Grupo <- paste0("G", cl$cluster)
    list(d = d, inercias = inercias)
  })
  perfil <- reactive({
    km()$d |> group_by(Grupo) |>
      summarise(clientes = n(), conversion = mean(suscribio) * 100, across(all_of(input$km_vars), mean))
  })
  output$km_codo <- renderPlotly({
    plot_ly(x = 2:8, y = km()$inercias, type = "scatter", mode = "lines+markers", line = list(color = C_PRIM, width = 3)) |>
      tema(xaxis = list(title = "k"), yaxis = list(title = "Inercia"),
           shapes = list(list(type = "line", x0 = input$km_k, x1 = input$km_k, yref = "paper", y0 = 0, y1 = 1,
                              line = list(dash = "dot", color = C_SEC))))
  })
  output$km_conv <- renderPlotly({
    p <- perfil()
    plot_ly(p, x = ~Grupo, y = ~conversion, type = "bar", text = ~pct(conversion), textposition = "outside",
            marker = list(color = PALETA[seq_len(nrow(p))])) |> tema(yaxis = list(title = "Conversión (%)"))
  })
  output$km_radar <- renderPlotly({
    p <- perfil(); d <- km()$d; vars <- input$km_vars
    et <- names(VARS_NUM)[match(vars, VARS_NUM)]
    fig <- plot_ly()
    for (i in seq_len(nrow(p))) {
      r <- sapply(vars, function(v) (p[[v]][i] - min(d[[v]])) / max(diff(range(d[[v]])), 1e-9))
      fig <- fig |> add_trace(type = "scatterpolar", fill = "toself", mode = "lines",
                              r = c(r, r[1]), theta = c(et, et[1]), name = p$Grupo[i],
                              line = list(color = PALETA[i]), fillcolor = paste0(PALETA[i], "55"))
    }
    fig |> tema(polar = list(bgcolor = "rgba(0,0,0,0)", radialaxis = list(range = c(0, 1))))
  })
  output$km_tabla <- renderDT({
    datatable(perfil(), rownames = FALSE, options = list(dom = "t"), class = "compact") |>
      formatRound(columns = c("conversion", input$km_vars), digits = 2)
  })

  output$mod_roc <- renderPlotly({
    fig <- plot_ly()
    for (i in seq_along(MODELOS)) {
      n <- names(MODELOS)[i]; r <- roc_df(Y_TEST, PROBS[[n]])
      fig <- fig |> add_trace(data = r, x = ~fpr, y = ~tpr, type = "scatter", mode = "lines",
                              name = sprintf("%s (AUC=%.3f)", n, auc(Y_TEST, PROBS[[n]])), line = list(width = 3, color = PALETA[i]))
    }
    fig |> add_trace(x = c(0, 1), y = c(0, 1), type = "scatter", mode = "lines", name = "Azar",
                     line = list(dash = "dot", color = C_GRIS)) |>
      tema(xaxis = list(title = "Tasa de falsos positivos"), yaxis = list(title = "Sensibilidad"))
  })
  output$mod_tabla <- renderTable(TABLA_MET, digits = 3)
  met_umbral <- reactive(metricas(Y_TEST, PROBS[[input$mod_sel]], input$mod_umbral))
  output$mod_kpis <- renderUI({
    m <- met_umbral()
    layout_columns(col_widths = c(3, 3, 3, 3),
      vbox("Exactitud", pct(m$Exactitud * 100)),
      vbox("Precisión", pct(m$Precision * 100), "éxito entre llamados", "secondary"),
      vbox("Sensibilidad", pct(m$Recall * 100), "suscriptores captados", "success"),
      vbox("F1-Score", sprintf("%.3f", m$F1), NULL, "warning"))
  })
  output$mod_conf <- renderPlotly({
    m <- met_umbral(); z <- matrix(c(m$tn, m$fn, m$fp, m$tp), 2)
    txt <- matrix(c(paste("VN<br>", num(m$tn)), paste("FN<br>", num(m$fn)), paste("FP<br>", num(m$fp)), paste("VP<br>", num(m$tp))), 2)
    plot_ly(x = c("Predice: No", "Predice: Sí"), y = c("Real: No", "Real: Sí"), z = z, type = "heatmap",
            colorscale = "Teal", showscale = FALSE, text = txt, texttemplate = "%{text}") |>
      tema(title = "Matriz de confusión", yaxis = list(autorange = "reversed"))
  })
  output$mod_dist <- renderPlotly({
    d <- data.frame(p = PROBS[[input$mod_sel]], Real = ifelse(Y_TEST == 1, "Sí", "No"))
    plot_ly(d, x = ~p, color = ~Real, colors = COLOR_Y, type = "histogram", histnorm = "probability density",
            opacity = .7, nbinsx = 50) |>
      tema(barmode = "overlay", title = "Probabilidades predichas", xaxis = list(title = "Probabilidad"),
           shapes = list(list(type = "line", x0 = input$mod_umbral, x1 = input$mod_umbral, yref = "paper", y0 = 0, y1 = 1,
                              line = list(color = C_SEC, width = 3))))
  })
  output$mod_imp <- renderPlotly({
    imp <- sort(mod_rf$variable.importance)
    plot_ly(x = imp, y = factor(names(imp), levels = names(imp)), type = "bar", orientation = "h",
            marker = list(color = C_PRIM)) |> tema(xaxis = list(title = "Importancia"), yaxis = list(title = ""))
  })
  output$mod_gain <- renderPlotly({
    fig <- plot_ly()
    for (i in seq_along(MODELOS)) {
      o <- order(-PROBS[[i]]); y <- Y_TEST[o]
      g <- data.frame(x = seq_along(y) / length(y) * 100, y = cumsum(y) / sum(y) * 100)[seq(1, length(y), 20), ]
      fig <- fig |> add_trace(data = g, x = ~x, y = ~y, type = "scatter", mode = "lines", name = names(MODELOS)[i],
                              line = list(width = 3, color = PALETA[i]))
    }
    fig |> add_trace(x = c(0, 100), y = c(0, 100), type = "scatter", mode = "lines", name = "Azar",
                     line = list(dash = "dot", color = C_GRIS)) |>
      tema(xaxis = list(title = "% clientes contactados"), yaxis = list(title = "% suscriptores captados"))
  })

  cliente <- reactive({
    data.frame(edad = input$s_edad, llamadas_campania = input$s_llam,
               contactos_previos = ifelse(input$s_prev == "Sin campaña previa", 0, 1),
               ESCENARIOS[[input$s_esc]],
               trabajo = input$s_trabajo, estado_civil = input$s_civil, educacion = input$s_edu,
               mora_credito = input$s_mora, hipoteca = input$s_hip, prestamo_personal = input$s_pres,
               tipo_contacto = input$s_cont, mes = input$s_mes, dia_semana = input$s_dia,
               contactado_antes = ifelse(input$s_prev == "Éxito", "Sí", "No"),
               resultado_anterior = input$s_prev, stringsAsFactors = FALSE)
  })
  a_factores <- function(nd) { for (v in PRED_CAT) nd[[v]] <- factor(nd[[v]], levels = NIVELES[[v]]); nd }
  output$s_gauge <- renderPlotly({
    p <- predecir(MODELOS[[input$s_mod]], a_factores(cliente())) * 100
    col <- if (p < 20) C_ROSA else if (p < 50) C_SEC else C_PRIM
    plot_ly(type = "indicator", mode = "gauge+number", value = p,
            number = list(suffix = "%", font = list(size = 50, color = col)),
            title = list(text = "Probabilidad estimada"),
            gauge = list(axis = list(range = c(0, 100)), bar = list(color = col),
                         steps = list(list(range = c(0, 20), color = "rgba(251,113,133,.15)"),
                                      list(range = c(20, 50), color = "rgba(245,158,11,.15)"),
                                      list(range = c(50, 100), color = "rgba(45,212,191,.15)")),
                         threshold = list(line = list(color = "white", width = 3), value = mean(banco$suscribio) * 100))) |> tema()
  })
  output$s_msg <- renderUI({
    p <- predecir(MODELOS[[input$s_mod]], a_factores(cliente()))
    if (p >= .5) caja("<b>Prioridad alta</b>: incluir en el primer tramo de contactos.", "idea", "Probabilidad elevada")
    else if (p >= .2) caja("<b>Prioridad media</b>: contactar según capacidad operativa.", "alerta", "Probabilidad intermedia")
    else caja("<b>Prioridad baja</b> bajo el escenario seleccionado.", "aprende", "Probabilidad reducida")
  })
  output$s_ice <- renderPlotly({
    v <- input$s_var
    vals <- switch(v, edad = seq(18, 90, 2), llamadas_campania = 1:20, euribor_3m = seq(.6, 5, length.out = 30),
                   mes = ORDEN_MES, trabajo = NIVELES$trabajo)
    nd <- cliente()[rep(1, length(vals)), ]; nd[[v]] <- vals
    p <- predecir(MODELOS[[input$s_mod]], a_factores(nd)) * 100
    if (is.character(vals)) {
      plot_ly(x = factor(vals, levels = vals), y = p, type = "bar",
              marker = list(color = ifelse(vals == cliente()[[v]], C_SEC, C_PRIM))) |> tema(yaxis = list(title = "Probabilidad (%)"))
    } else {
      plot_ly(x = vals, y = p, type = "scatter", mode = "lines", fill = "tozeroy",
              line = list(color = C_PRIM, width = 3), fillcolor = "rgba(45,212,191,.15)") |>
        tema(yaxis = list(title = "Probabilidad (%)"),
             shapes = list(list(type = "line", x0 = cliente()[[v]], x1 = cliente()[[v]], yref = "paper", y0 = 0, y1 = 1,
                                line = list(color = C_SEC, dash = "dot"))))
    }
  })

  negocio <- reactive({
    p <- PROBS[[input$n_mod]]; f <- input$n_escala / length(Y_TEST)
    u <- seq(.01, .99, .01)
    res <- data.frame(umbral = u, t(sapply(u, function(t) {
      s <- p >= t; c(llamadas = sum(s) * f, contratos = sum(Y_TEST[s]) * f,
                     beneficio = (sum(Y_TEST[s]) * input$n_ingreso - sum(s) * input$n_coste) * f)
    })))
    list(res = res, todos = (sum(Y_TEST) * input$n_ingreso - length(Y_TEST) * input$n_coste) * f,
         opt = res[which.max(res$beneficio), ], total = sum(Y_TEST) * f)
  })
  output$n_kpis <- renderUI({
    n <- negocio(); o <- n$opt
    layout_columns(col_widths = c(3, 3, 3, 3),
      vbox("Llamar a toda la base", paste(num(n$todos), "€"), NULL, "secondary"),
      vbox("Con modelo", paste(num(o$beneficio), "€"), sprintf("umbral óptimo %.2f", o$umbral)),
      vbox("Ganancia incremental", paste(num(o$beneficio - n$todos), "€"), NULL, "success"),
      vbox("Llamadas ahorradas", pct((1 - o$llamadas / input$n_escala) * 100, 0),
           sprintf("captando el %.0f%% de contratos", o$contratos / n$total * 100), "warning"))
  })
  output$n_curva <- renderPlotly({
    n <- negocio()
    plot_ly(n$res, x = ~umbral, y = ~beneficio, type = "scatter", mode = "lines", fill = "tozeroy", name = "Con el modelo",
            line = list(color = C_PRIM, width = 4), fillcolor = "rgba(45,212,191,.12)") |>
      add_trace(x = n$opt$umbral, y = n$opt$beneficio, mode = "markers+text", text = "Óptimo", textposition = "top center",
                marker = list(size = 14, color = C_SEC, symbol = "diamond"), name = "Óptimo", fill = "none") |>
      tema(xaxis = list(title = "Umbral de probabilidad"), yaxis = list(title = "Beneficio neto (€)"),
           shapes = list(list(type = "line", xref = "paper", x0 = 0, x1 = 1, y0 = n$todos, y1 = n$todos,
                              line = list(dash = "dot", color = C_SEC))))
  })
  output$n_texto <- renderUI({
    caja(sprintf("Con un costo de <b>%.0f €</b> por llamada y <b>%.0f €</b> de margen por contrato, la probabilidad de
                  equilibrio es <b>%.1f%%</b>. La línea punteada indica el beneficio de llamar a toda la cartera.",
                 input$n_coste, input$n_ingreso, input$n_coste / input$n_ingreso * 100))
  })
}

shinyApp(ui, server)
