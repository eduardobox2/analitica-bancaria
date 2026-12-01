# Verifica qué paquetes requeridos faltan en la biblioteca local de R y los instala desde CRAN
paquetes <- c("shiny", "bslib", "plotly", "dplyr", "tidyr", "ranger", "DT")
faltan <- paquetes[!paquetes %in% rownames(installed.packages())]
if (length(faltan)) install.packages(faltan, repos = "https://cloud.r-project.org")
cat("Paquetes listos. Ejecuta ahora: shiny::runApp('R')\n")
