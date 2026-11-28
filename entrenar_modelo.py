"""T04 - Entrena el modelo de predicción de fallas y guarda modelos/modelo.pkl.

Uso:  python entrenar_modelo.py          (lee los datos desde Supabase)
      python entrenar_modelo.py --csv    (lee ai4i2020_limpio.csv, sin internet)
"""
import json
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

# Entradas del modelo. NO se usan twf, hdf, pwf, osf, rnf ni modo_falla:
# son parte de la respuesta (fuga de información).
VARIABLES_BASE = ["temp_aire_k", "temp_proceso_k", "velocidad_rpm", "torque_nm",
                  "desgaste_min", "delta_temp_k", "potencia_w", "sobreesfuerzo"]
VARIABLES = VARIABLES_BASE + ["tipo_L", "tipo_M", "tipo_H"]
SEMILLA = 42


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    X = df[VARIABLES_BASE].astype(float).copy()
    for t in ("L", "M", "H"):
        X[f"tipo_{t}"] = (df["tipo"] == t).astype(int)
    return X[VARIABLES]


def cargar_datos(usar_csv: bool) -> pd.DataFrame:
    if not usar_csv:
        try:
            from servicios.supabase_client import leer_tabla
            df = leer_tabla()
            print(f"Datos leídos desde Supabase: {len(df)} registros")
            return df
        except Exception as e:
            print(f"No se pudo leer Supabase ({e}). Se usará el CSV local.")
    df = pd.read_csv("ai4i2020_limpio.csv")
    print(f"Datos leídos desde ai4i2020_limpio.csv: {len(df)} registros")
    return df


def main():
    df = cargar_datos("--csv" in sys.argv)
    X, y = preparar(df), df["falla_maquina"].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMILLA)

    modelo = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced",
        random_state=SEMILLA, n_jobs=-1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    f1_cv = cross_val_score(modelo, X_tr, y_tr, cv=cv, scoring="f1")

    modelo.fit(X_tr, y_tr)
    prob = modelo.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_te, pred).ravel()

    metricas = {
        "registros_entrenamiento": int(len(X_tr)),
        "registros_prueba": int(len(X_te)),
        "fallas_en_prueba": int(y_te.sum()),
        "recall": round(float(recall_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
        "f1_validacion_cruzada_media": round(float(f1_cv.mean()), 4),
        "f1_validacion_cruzada_desv": round(float(f1_cv.std()), 4),
        "matriz_confusion": {"verdaderos_negativos": int(vn), "falsos_positivos": int(fp),
                             "falsos_negativos": int(fn), "verdaderos_positivos": int(vp)},
        "importancia_variables": dict(sorted(
            ((v, round(float(i), 4)) for v, i in zip(VARIABLES, modelo.feature_importances_)),
            key=lambda x: -x[1])),
        "fecha_entrenamiento": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "modelo": "RandomForestClassifier (200 árboles, class_weight='balanced')",
    }

    os.makedirs("modelos", exist_ok=True)
    # Modelo final: se reentrena con todos los datos para usarlo en la web.
    modelo.fit(X, y)
    joblib.dump({"modelo": modelo, "variables": VARIABLES}, "modelos/modelo.pkl", compress=3)
    with open("modelos/metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    print("\n=== RESULTADOS EN EL CONJUNTO DE PRUEBA (20 %) ===")
    print(f"Fallas en prueba : {metricas['fallas_en_prueba']} de {metricas['registros_prueba']}")
    print(f"Recall           : {metricas['recall']:.3f}  (fallas detectadas / fallas reales)")
    print(f"Precisión        : {metricas['precision']:.3f}  (alertas correctas / alertas emitidas)")
    print(f"F1               : {metricas['f1']:.3f}")
    print(f"ROC AUC          : {metricas['roc_auc']:.3f}")
    print(f"F1 valid. cruzada: {metricas['f1_validacion_cruzada_media']:.3f} "
          f"± {metricas['f1_validacion_cruzada_desv']:.3f}")
    print("Matriz de confusión:")
    print(f"                 Pred. sin falla  Pred. falla")
    print(f"  Real sin falla {vn:>14} {fp:>12}")
    print(f"  Real falla     {fn:>14} {vp:>12}")
    print("\nVariables más importantes:")
    for v, i in list(metricas["importancia_variables"].items())[:5]:
        print(f"  {v:<15} {i:.3f}")
    print("\nModelo guardado en modelos/modelo.pkl y métricas en modelos/metricas.json")


if __name__ == "__main__":
    main()
