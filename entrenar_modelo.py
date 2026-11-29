"""T04 - Entrena el modelo de predicción de fallas y guarda modelos/modelo.pkl.

Uso:  python entrenar_modelo.py          (lee los datos desde Supabase)
      python entrenar_modelo.py --csv    (lee ai4i2020_limpio.csv, sin internet)
"""
import json
import os
import sys
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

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


NOMBRES_VARIABLES = {"temp_aire_k": "Temp. aire", "temp_proceso_k": "Temp. proceso",
                     "velocidad_rpm": "Velocidad", "torque_nm": "Torque", "desgaste_min": "Desgaste",
                     "delta_temp_k": "Dif. temp.", "potencia_w": "Potencia", "sobreesfuerzo": "Sobreesfuerzo",
                     "tipo_L": "Tipo L", "tipo_M": "Tipo M", "tipo_H": "Tipo H"}


REFERENCIA = "Referencia (siempre «sin falla»)"


def _evaluar(modelo, X_tr, y_tr, X_te, y_te, cv):
    """Métricas en el 20 % de prueba con umbral 0,5. El umbral ajustado se elige con
    validación cruzada SOLO en entrenamiento (nunca con el conjunto de prueba)."""
    es_referencia = isinstance(modelo, DummyClassifier)
    umbral = None
    if not es_referencia:
        oof = cross_val_predict(modelo, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        umbrales = np.round(np.arange(0.05, 0.96, 0.01), 2)
        f1s = [f1_score(y_tr, (oof >= t).astype(int)) for t in umbrales]
        umbral = float(umbrales[int(np.argmax(f1s))])
        # Curva del umbral en VALIDACIÓN (predicciones fuera de pliegue), como pide el curso
        curva_umbral = [{"umbral": float(t), "precision": round(float(precision_score(y_tr, (oof >= t).astype(int),
                                                                                       zero_division=0)), 4),
                         "recall": round(float(recall_score(y_tr, (oof >= t).astype(int))), 4),
                         "f1": round(float(f), 4)}
                        for t, f in zip(umbrales, f1s) if round(t * 100) % 5 == 0]
    ajuste = None if es_referencia else _diagnostico_ajuste(modelo, X_tr, y_tr, cv)
    modelo.fit(X_tr, y_tr)
    p = modelo.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, p)
    prec, rec, _ = precision_recall_curve(y_te, p)
    pred = (p >= 0.5).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    return {
        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "especificidad": round(float(vn / (vn + fp)), 4),
        "exactitud": round(float((vp + vn) / len(y_te)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, p)), 4),
        "pr_auc": round(float(average_precision_score(y_te, p)), 4),
        "fallas_en_prueba": int(y_te.sum()),
        "matriz_confusion": {"verdaderos_negativos": int(vn), "falsos_positivos": int(fp),
                             "falsos_negativos": int(fn), "verdaderos_positivos": int(vp)},
        "umbral_ajustado": umbral,
        "f1_umbral_ajustado": (None if umbral is None else
                               round(float(f1_score(y_te, (p >= umbral).astype(int))), 4)),
        "curva_umbral_validacion": None if umbral is None else curva_umbral,
        "ajuste": None if ajuste is None else {
            **ajuste, "f1_prueba": round(float(f1_score(y_te, pred)), 4),
            "prueba_confirma_validacion": bool(abs(f1_score(y_te, pred) - ajuste["f1_validacion_cruzada_media"]) <= 0.05)},
        "curva_roc": _reducir(fpr, tpr, "fpr", "tpr"),
        "curva_pr": _reducir(rec, prec, "recall", "precision"),
    }


def _diagnostico_ajuste(modelo, X_tr, y_tr, cv):
    """Sobreajuste y subajuste (curso, diap. 13 y 28): F1 en entrenamiento frente a F1 en validación
    cruzada; la desviación entre particiones mide la estabilidad del modelo."""
    f1_tr = f1_score(y_tr, clone(modelo).fit(X_tr, y_tr).predict(X_tr))
    f1_cv = cross_val_score(clone(modelo), X_tr, y_tr, cv=cv, scoring="f1")
    brecha = f1_tr - f1_cv.mean()
    if f1_tr < 0.5 and f1_cv.mean() < 0.5:
        estado = "Subajuste: desempeño bajo en entrenamiento y en validación (modelo demasiado simple)."
    elif brecha > 0.10:
        estado = ("Sobreajuste: mucho mejor en entrenamiento que en validación (memoriza parte de los datos de "
                  "entrenamiento).")
    else:
        estado = "Buen ajuste: desempeño consistente en datos no vistos."
    return {"f1_entrenamiento": round(float(f1_tr), 4), "f1_validacion_cruzada_media": round(float(f1_cv.mean()), 4),
            "f1_validacion_cruzada_desv": round(float(f1_cv.std()), 4),
            "f1_por_particion": [round(float(v), 4) for v in f1_cv], "brecha": round(float(brecha), 4),
            "diagnostico": estado}


def _reducir(x, y, nx, ny, n=60):
    """Pocos puntos de una curva (para guardarla en metricas.json y graficarla en la web)."""
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))
    return [{nx: round(float(x[i]), 4), ny: round(float(y[i]), 4)} for i in idx]


def comparar_modelos(X, y, X_tr, X_te, y_tr, y_te, cv):
    """Clasificación de la falla (0/1): referencia base, regresión logística, árbol de
    decisión y Random Forest, con la misma división de datos y el mismo umbral (0,5).
    La regresión lineal NO se usa aquí: predice valores numéricos (herramientas/regresion.py)."""
    rejilla = GridSearchCV(DecisionTreeClassifier(random_state=SEMILLA),
                           {"max_depth": [3, 4, 5, 6, 8, 10, None], "min_samples_leaf": [1, 5, 10],
                            "min_samples_split": [2, 10], "ccp_alpha": [0.0, 0.0005, 0.001],
                            "class_weight": [None, "balanced"]}, scoring="f1", cv=cv).fit(X_tr, y_tr)
    candidatos = {
        REFERENCIA: DummyClassifier(strategy="most_frequent"),
        "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Árbol de decisión": DecisionTreeClassifier(random_state=SEMILLA, **rejilla.best_params_),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                class_weight="balanced", random_state=SEMILLA, n_jobs=-1),
    }
    resultados = {n: _evaluar(m, X_tr, y_tr, X_te, y_te, cv) for n, m in candidatos.items()}

    # Modelos finales (todos los datos) para el simulador; el Random Forest se guarda aparte.
    finales = {n: m.fit(X, y) for n, m in candidatos.items() if n not in ("Random Forest", REFERENCIA)}

    arbol = finales["Árbol de decisión"]
    sin_limite = _diagnostico_ajuste(DecisionTreeClassifier(random_state=SEMILLA), X_tr, y_tr, cv)
    fig, ax = plt.subplots(figsize=(16, 7), dpi=110)
    plot_tree(arbol, max_depth=2, feature_names=[NOMBRES_VARIABLES.get(v, v) for v in VARIABLES],
              class_names=["Sin falla", "Falla"], filled=True, rounded=True, fontsize=9, impurity=False,
              proportion=False, ax=ax)
    for t in ax.texts:  # etiquetas de scikit-learn en español
        t.set_text(t.get_text().replace("samples", "registros").replace("value", "[sin falla, falla]")
                   .replace("class", "clase").replace("True", "Sí").replace("False", "No"))
    ax.set_title("Árbol de decisión: primeros 3 niveles (cada rama: ¿se cumple la condición?)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join("modelos", "arbol.png"))
    plt.close(fig)

    logi = finales["Regresión logística"][-1]
    # Coeficientes por desviación estándar (variables estandarizadas) y razón de probabilidades
    # (odds ratio = e^coef): cuántas veces se multiplican las probabilidades de falla.
    coef = {v: {"coeficiente": round(float(cf), 4), "odds_ratio": round(float(np.exp(cf)), 3)}
            for v, cf in sorted(zip(VARIABLES, logi.coef_[0]), key=lambda x: -abs(x[1]))}
    return {"resultados": resultados, "coeficientes": coef,
            "arbol": {"parametros": {"profundidad_maxima": rejilla.best_params_["max_depth"] or "sin límite",
                                     "minimo_por_hoja": rejilla.best_params_["min_samples_leaf"],
                                     "minimo_para_dividir": rejilla.best_params_["min_samples_split"],
                                     "poda_ccp_alpha": rejilla.best_params_["ccp_alpha"],
                                     "pesos_de_clase": rejilla.best_params_["class_weight"] or "ninguno"},
                      "f1_validacion_cruzada": round(float(rejilla.best_score_), 4),
                      "combinaciones_probadas": int(len(rejilla.cv_results_["params"])),
                      "contraste_sin_limite": {"descripcion": "Árbol sin límite de profundidad ni poda",
                                               **sin_limite},
                      "profundidad": int(arbol.get_depth()), "hojas": int(arbol.get_n_leaves()),
                      "reglas_principales": export_text(arbol, feature_names=VARIABLES, max_depth=2)}}, finales


def _resumen_regresion(df):
    """Ejemplo base de regresión lineal (valor numérico): torque según la velocidad (simple)
    y agregando temperaturas y desgaste (múltiple). El agente puede hacer otras combinaciones."""
    from herramientas.regresion import comparar_regresiones
    return comparar_regresiones("torque_nm", "velocidad_rpm",
                                ["velocidad_rpm", "temp_aire_c", "temp_proceso_c", "desgaste_min"], df=df)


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
    # OOB (fuera de bolsa): ¿cuántas fallas de entrenamiento quedan fuera de alguna muestra bootstrap?
    veces_fuera = np.zeros(len(X_tr))
    for indices in modelo.estimators_samples_:
        dentro = np.zeros(len(X_tr), dtype=bool)
        dentro[indices] = True
        veces_fuera += ~dentro
    fallas_tr = y_tr.to_numpy() == 1
    perm = permutation_importance(modelo, X_te, y_te, scoring="average_precision", n_repeats=10,
                                  random_state=SEMILLA, n_jobs=-1)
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
        "importancia_permutacion": dict(sorted(
            ((v, round(float(m_), 4)) for v, m_ in zip(VARIABLES, perm.importances_mean)),
            key=lambda x: -x[1])),
        "oob": {"fallas_entrenamiento": int(fallas_tr.sum()),
                "fallas_con_estimacion_oob": int((veces_fuera[fallas_tr] > 0).sum()),
                "sin_falla_con_estimacion_oob_pct": round(float(100 * (veces_fuera[~fallas_tr] > 0).mean()), 1),
                "uso": ("Con class_weight='balanced', scikit-learn sortea las muestras bootstrap según su peso: "
                        "las fallas (peso alto) entran en casi todas las muestras y casi nunca quedan fuera de "
                        "bolsa, así que la estimación OOB no puede evaluar la detección de fallas. Por eso el "
                        "modelo se valida con validación cruzada estratificada y con el 20 % de prueba.")},
        "fecha_entrenamiento": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "modelo": "RandomForestClassifier (200 árboles, class_weight='balanced')",
    }

    os.makedirs("modelos", exist_ok=True)
    comparacion, finales = comparar_modelos(X, y, X_tr, X_te, y_tr, y_te, cv)
    metricas["comparacion_modelos"] = comparacion["resultados"]
    metricas["arbol"] = comparacion["arbol"]
    metricas["coeficientes_logistica"] = comparacion["coeficientes"]
    metricas["regresion_lineal"] = _resumen_regresion(df)
    # Modelo final: se reentrena con todos los datos para usarlo en la web.
    modelo.fit(X, y)
    joblib.dump({"modelo": modelo, "variables": VARIABLES}, "modelos/modelo.pkl", compress=3)
    finales["Random Forest"] = modelo
    joblib.dump({"modelos": finales, "variables": VARIABLES}, "modelos/modelos.pkl", compress=3)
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
    o = metricas["oob"]
    print(f"OOB: {o['fallas_con_estimacion_oob']} de {o['fallas_entrenamiento']} fallas de entrenamiento quedan "
          f"fuera de bolsa en algún árbol -> se usa validación cruzada en su lugar")
    print("\nVariables más importantes (impureza):")
    for v, i in list(metricas["importancia_variables"].items())[:5]:
        print(f"  {v:<15} {i:.3f}")
    print("Importancia por permutación (pérdida de PR AUC en prueba):")
    for v, i in list(metricas["importancia_permutacion"].items())[:5]:
        print(f"  {v:<15} {i:.3f}")
    print("\n=== CLASIFICACIÓN: ¿FALLARÁ LA MÁQUINA? (mismo 20 % de prueba, umbral 0,5) ===")
    print(f"{'Modelo':<34}{'Recall':>7}{'Precis.':>8}{'F1':>7}{'ROC AUC':>8}{'PR AUC':>8}{'Detecta':>9}{'F.alarm.':>9}")
    for nombre, r in metricas["comparacion_modelos"].items():
        mc = r["matriz_confusion"]
        print(f"{nombre:<34}{r['recall']:>7.3f}{r['precision']:>8.3f}{r['f1']:>7.3f}{r['roc_auc']:>8.3f}"
              f"{r['pr_auc']:>8.3f}"
              f"{str(mc['verdaderos_positivos']) + '/' + str(r['fallas_en_prueba']):>9}{mc['falsos_positivos']:>9}")
    print(f"Árbol de decisión elegido por validación cruzada: {metricas['arbol']['parametros']}")
    print("\n=== SOBREAJUSTE Y ESTABILIDAD (F1 en entrenamiento vs. validación cruzada de 5 particiones) ===")
    filas = [(n, r["ajuste"]) for n, r in metricas["comparacion_modelos"].items() if r.get("ajuste")]
    filas.append(("Árbol sin límite (contraste)", metricas["arbol"]["contraste_sin_limite"]))
    for nombre, a in filas:
        prueba = f" | prueba {a['f1_prueba']:.3f}" if "f1_prueba" in a else ""
        print(f"{nombre:<30} entren. {a['f1_entrenamiento']:.3f} | valid. {a['f1_validacion_cruzada_media']:.3f} "
              f"± {a['f1_validacion_cruzada_desv']:.3f}{prueba} | {a['diagnostico'].split(':')[0]}")
    rl = metricas["regresion_lineal"]
    print(f"\n=== REGRESIÓN (valor numérico): predecir {rl['variable_y']} (20 % de prueba) ===")
    print(f"{'Modelo':<34}{'MAE':>8}{'RMSE':>8}{'R²':>8}{'R² aj.':>8}")
    for fila in rl["comparacion"]:
        r2a = "" if fila["r2_ajustado"] is None else f"{fila['r2_ajustado']:.3f}"
        r2 = 0.0 if abs(fila['r2']) < 0.0005 else fila['r2']
        print(f"{fila['modelo']:<34}{fila['mae']:>8.3f}{fila['rmse']:>8.3f}{r2:>8.3f}{r2a:>8}")
    print("\nModelos guardados en modelos/modelo.pkl y modelos/modelos.pkl; métricas en modelos/metricas.json;"
          " diagrama del árbol en modelos/arbol.png")


if __name__ == "__main__":
    main()
