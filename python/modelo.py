import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from utils import cargar_datos

# Excluye 'duracion_seg' de los predictores porque solo se conoce tras finalizar la llamada (evita fuga de información)
VARS_NUM = ["edad", "llamadas_campania", "contactos_previos", "tasa_var_empleo", "ipc",
            "confianza_consumidor", "euribor_3m", "num_empleados"]
VARS_CAT = ["trabajo", "estado_civil", "educacion", "mora_credito", "hipoteca", "prestamo_personal",
            "tipo_contacto", "mes", "dia_semana", "contactado_antes", "resultado_anterior"]
VARIABLES = VARS_NUM + VARS_CAT

NOMBRES_MODELOS = {
    "Regresión Logística": "Combinación lineal de variables transformada a probabilidad; alta interpretabilidad.",
    "Random Forest": "Ensamble paralelo de árboles de decisión independientes; captura no linealidades.",
    "XGBoost": "Árboles secuenciales por gradiente que corrigen residuos previos.",
}


def _preprocesador(escalar: bool) -> ColumnTransformer:
    # Estandariza numéricas (cuando el modelo es lineal) y codifica categóricas con One-Hot
    num = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer([
        ("num", num, VARS_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), VARS_CAT),
    ])


def _crear_modelos(peso_pos: float) -> dict:
    # Instancia tres pipelines con ponderación inversa a la frecuencia de clase para corregir el desbalance
    return {
        "Regresión Logística": Pipeline([
            ("prep", _preprocesador(True)),
            ("modelo", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)),
        ]),
        "Random Forest": Pipeline([
            ("prep", _preprocesador(False)),
            ("modelo", RandomForestClassifier(n_estimators=250, max_depth=12, min_samples_leaf=5,
                                              class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
        ]),
        "XGBoost": Pipeline([
            ("prep", _preprocesador(False)),
            ("modelo", XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.85,
                                     colsample_bytree=0.8, scale_pos_weight=peso_pos, eval_metric="auc",
                                     n_jobs=-1, random_state=42)),
        ]),
    }


def metricas(y_true, prob, umbral: float = 0.5) -> dict:
    # Binariza las probabilidades según el umbral dado y calcula métricas de clasificación y ranking
    pred = (prob >= umbral).astype(int)
    return {
        "AUC-ROC": roc_auc_score(y_true, prob),
        "AUC-PR": average_precision_score(y_true, prob),
        "Exactitud": accuracy_score(y_true, pred),
        "Precisión": precision_score(y_true, pred, zero_division=0),
        "Sensibilidad (Recall)": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
    }


@st.cache_resource(show_spinner="Entrenando modelos predictivos...")
def entrenar() -> dict:
    # Divide 75/25 estratificado por la variable objetivo, entrena los tres pipelines y evalúa sobre test
    df = cargar_datos()
    X, y = df[VARIABLES], df["suscribio"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    peso_pos = (y_tr == 0).sum() / (y_tr == 1).sum()

    modelos = _crear_modelos(peso_pos)
    probs, curvas, tabla = {}, {}, []
    for nombre, m in modelos.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        probs[nombre] = p
        fpr, tpr, _ = roc_curve(y_te, p)
        curvas[nombre] = (fpr, tpr)
        tabla.append({"Modelo": nombre, **metricas(y_te, p)})

    return {
        "modelos": modelos, "X_test": X_te, "y_test": y_te.to_numpy(), "probs": probs,
        "curvas": curvas, "tabla": pd.DataFrame(tabla).set_index("Modelo"),
        "n_train": len(X_tr), "n_test": len(X_te),
    }


@st.cache_data(show_spinner="Calculando importancia de variables...")
def importancia(nombre_modelo: str) -> pd.DataFrame:
    # Estima la caída media del AUC-ROC al permutar aleatoriamente cada predictor sobre una muestra de prueba
    r = entrenar()
    X, y = r["X_test"], r["y_test"]
    idx = np.random.default_rng(0).choice(len(X), size=min(4000, len(X)), replace=False)
    pi = permutation_importance(r["modelos"][nombre_modelo], X.iloc[idx], y[idx],
                                scoring="roc_auc", n_repeats=4, random_state=0, n_jobs=1)
    return (pd.DataFrame({"Variable": VARIABLES, "Importancia": pi.importances_mean, "Desv": pi.importances_std})
              .sort_values("Importancia", ascending=True))


def coeficientes_logistica() -> pd.DataFrame:
    # Extrae los pesos lineales y sus odds ratios (exp(beta)) del modelo logístico entrenado
    m = entrenar()["modelos"]["Regresión Logística"]
    nombres = m.named_steps["prep"].get_feature_names_out()
    coef = m.named_steps["modelo"].coef_[0]
    d = pd.DataFrame({"Variable": [n.split("__", 1)[1] for n in nombres], "Coeficiente": coef})
    d["Odds ratio"] = np.exp(d["Coeficiente"])
    return d.sort_values("Coeficiente")


def curva_ganancia(y_true, prob) -> pd.DataFrame:
    # Ordena clientes de mayor a menor probabilidad predicha para calcular captación acumulada y lift
    orden = np.argsort(-prob)
    y_ord = np.asarray(y_true)[orden]
    pct = np.arange(1, len(y_ord) + 1) / len(y_ord)
    captados = np.cumsum(y_ord) / y_ord.sum()
    return pd.DataFrame({"pct_contactados": pct * 100, "pct_captados": captados * 100,
                         "lift": captados / pct})


@st.cache_data(show_spinner="Agrupando clientes...")
def segmentar(df: pd.DataFrame, variables: tuple, k: int):
    # Estandariza las variables seleccionadas, evalúa inercias para k=2..8 y ajusta K-Means con k grupos
    X = StandardScaler().fit_transform(df[list(variables)])
    inercias = [KMeans(n_clusters=kk, n_init=5, random_state=42).fit(X).inertia_ for kk in range(2, 9)]
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    idx = np.random.default_rng(0).choice(len(X), size=min(5000, len(X)), replace=False)
    sil = silhouette_score(X[idx], km.labels_[idx])
    return km.labels_, inercias, sil
