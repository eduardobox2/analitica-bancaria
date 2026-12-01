from pathlib import Path

import numpy as np
import pandas as pd

# Define rutas absolutas al CSV crudo de origen y al CSV procesado de salida
RAIZ = Path(__file__).resolve().parents[1]
ORIGEN = RAIZ / "data" / "raw" / "bank-additional" / "bank-additional-full.csv"
DESTINO = RAIZ / "data" / "banco_limpio.csv"

# Diccionarios de traducción de categorías originales en inglés a etiquetas en español
TRAD_TRABAJO = {
    "admin.": "Administrativo", "blue-collar": "Obrero", "technician": "Técnico",
    "services": "Servicios", "management": "Gerencia", "retired": "Jubilado",
    "entrepreneur": "Emprendedor", "self-employed": "Autónomo",
    "housemaid": "Empleada doméstica", "unemployed": "Desempleado",
    "student": "Estudiante", "unknown": "Desconocido",
}
TRAD_CIVIL = {"married": "Casado", "single": "Soltero", "divorced": "Divorciado", "unknown": "Desconocido"}
TRAD_EDU = {
    "basic.4y": "Básica 4 años", "basic.6y": "Básica 6 años", "basic.9y": "Básica 9 años",
    "high.school": "Secundaria", "professional.course": "Técnica/Profesional",
    "university.degree": "Universitaria", "illiterate": "Sin estudios", "unknown": "Desconocido",
}
TRAD_SN = {"yes": "Sí", "no": "No", "unknown": "Desconocido"}
TRAD_CONTACTO = {"cellular": "Celular", "telephone": "Teléfono fijo"}
TRAD_MES = {"mar": "Mar", "apr": "Abr", "may": "May", "jun": "Jun", "jul": "Jul",
            "aug": "Ago", "sep": "Sep", "oct": "Oct", "nov": "Nov", "dec": "Dic"}
NUM_MES = {"mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
           "sep": 9, "oct": 10, "nov": 11, "dec": 12}
TRAD_DIA = {"mon": "Lun", "tue": "Mar", "wed": "Mié", "thu": "Jue", "fri": "Vie"}
TRAD_POUT = {"nonexistent": "Sin campaña previa", "failure": "Fracaso", "success": "Éxito"}


def main() -> None:
    # Carga el archivo original delimitado por punto y coma y elimina filas duplicadas exactas
    df = pd.read_csv(ORIGEN, sep=";")
    df = df.drop_duplicates().reset_index(drop=True)

    # Reconstruye el año (2008-2010) sumando 1 cada vez que el mes retrocede en el orden cronológico del archivo
    mes_num = df["month"].map(NUM_MES).to_numpy()
    anio = 2008 + np.concatenate([[0], np.cumsum(np.diff(mes_num) < 0)])

    # Construye la tabla limpia mapeando categorías, convirtiendo el centinela 999 de pdays a -1 y binarizando el objetivo
    out = pd.DataFrame({
        "edad": df["age"],
        "trabajo": df["job"].map(TRAD_TRABAJO),
        "estado_civil": df["marital"].map(TRAD_CIVIL),
        "educacion": df["education"].map(TRAD_EDU),
        "mora_credito": df["default"].map(TRAD_SN),
        "hipoteca": df["housing"].map(TRAD_SN),
        "prestamo_personal": df["loan"].map(TRAD_SN),
        "tipo_contacto": df["contact"].map(TRAD_CONTACTO),
        "mes": df["month"].map(TRAD_MES),
        "mes_num": mes_num,
        "anio": anio,
        "dia_semana": df["day_of_week"].map(TRAD_DIA),
        "duracion_seg": df["duration"],
        "llamadas_campania": df["campaign"],
        "dias_desde_ultimo_contacto": df["pdays"].replace(999, -1),
        "contactos_previos": df["previous"],
        "resultado_anterior": df["poutcome"].map(TRAD_POUT),
        "tasa_var_empleo": df["emp.var.rate"],
        "ipc": df["cons.price.idx"],
        "confianza_consumidor": df["cons.conf.idx"],
        "euribor_3m": df["euribor3m"],
        "num_empleados": df["nr.employed"],
        "suscribio": (df["y"] == "yes").astype(int),
    })

    # Genera variables derivadas: clave mensual YYYY-MM, indicador de contacto previo, tramos etarios y duración en minutos
    out["periodo"] = out["anio"].astype(str) + "-" + out["mes_num"].astype(str).str.zfill(2)
    out["contactado_antes"] = np.where(out["dias_desde_ultimo_contacto"] >= 0, "Sí", "No")
    out["grupo_edad"] = pd.cut(
        out["edad"], bins=[16, 25, 35, 45, 55, 65, 100],
        labels=["17-25", "26-35", "36-45", "46-55", "56-65", "66+"]
    ).astype(str)
    out["duracion_min"] = (out["duracion_seg"] / 60).round(2)

    # Exporta el dataset limpio en codificación UTF-8 sin índice
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(DESTINO, index=False, encoding="utf-8")
    print(f"OK -> {DESTINO} ({out.shape[0]:,} filas, {out.shape[1]} columnas)")


if __name__ == "__main__":
    main()
