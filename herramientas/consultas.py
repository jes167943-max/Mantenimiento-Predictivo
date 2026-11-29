"""T03 - Herramientas de consulta: KPIs, Pareto de modos de falla y comparaciones.

Regla: si un parámetro es inválido se devuelve {"error": ...}; nunca se reemplaza
en silencio por un valor por defecto.
"""
import json
import os

import pandas as pd

TIPOS_VALIDOS = ("L", "M", "H")
NOMBRE_TIPO = {"L": "Baja", "M": "Media", "H": "Alta"}

MODOS = {
    "hdf": "HDF - Disipación de calor",
    "osf": "OSF - Sobreesfuerzo",
    "pwf": "PWF - Potencia",
    "twf": "TWF - Desgaste de herramienta",
    "rnf": "RNF - Falla aleatoria",
}

VARIABLES = {
    "temp_aire_c": "Temperatura del aire (°C)",
    "temp_proceso_c": "Temperatura del proceso (°C)",
    "delta_temp_k": "Diferencia de temperatura (K)",
    "velocidad_rpm": "Velocidad de rotación (rpm)",
    "torque_nm": "Torque (Nm)",
    "potencia_w": "Potencia (W)",
    "desgaste_min": "Desgaste de herramienta (min)",
    "sobreesfuerzo": "Sobreesfuerzo (desgaste × torque)",
}

_cache = {"df": None}


def establecer_datos(df: pd.DataFrame) -> None:
    """Permite inyectar los datos (lo usan las pruebas y app.py con su caché)."""
    _cache["df"] = df


def _datos() -> pd.DataFrame:
    if _cache["df"] is None:
        from servicios.supabase_client import leer_tabla  # import diferido
        _cache["df"] = leer_tabla()
    return _cache["df"]


def _filtrar_tipo(df: pd.DataFrame, tipo):
    """Devuelve (df_filtrado, error). tipo: None/'todos' o L, M, H."""
    if tipo is None or str(tipo).strip().lower() in ("", "todos", "todo", "all"):
        return df, None
    t = str(tipo).strip().upper()
    if t not in TIPOS_VALIDOS:
        return None, f"Tipo '{tipo}' no válido. Use L (Baja), M (Media), H (Alta) o 'todos'."
    return df[df["tipo"] == t], None


def kpis_generales(tipo: str = "todos") -> dict:
    """Registros, fallas, tasa de falla (%) y promedios de operación."""
    df, error = _filtrar_tipo(_datos(), tipo)
    if error:
        return {"error": error}
    registros = int(len(df))
    fallas = int(df["falla_maquina"].sum())
    return {
        "tipo": "todos" if tipo in (None, "", "todos") else str(tipo).upper(),
        "registros": registros,
        "fallas": fallas,
        "tasa_falla_pct": round(100 * fallas / registros, 2) if registros else 0.0,
        "promedios": {c: round(float(df[c].mean()), 2) for c in
                      ["temp_aire_c", "temp_proceso_c", "velocidad_rpm",
                       "torque_nm", "desgaste_min", "potencia_w"]},
    }


def pareto_modos_falla(tipo: str = "todos") -> list:
    """Casos por modo de falla (un registro puede tener más de un modo),
    ordenados de mayor a menor, con % y % acumulado."""
    df, error = _filtrar_tipo(_datos(), tipo)
    if error:
        return [{"error": error}]
    conteo = sorted(((m, int(df[m].sum())) for m in MODOS), key=lambda x: -x[1])
    total = sum(c for _, c in conteo)
    acumulado, salida = 0, []
    for modo, casos in conteo:
        pct = 100 * casos / total if total else 0.0
        acumulado += pct
        salida.append({"modo": modo.upper(), "descripcion": MODOS[modo], "casos": casos,
                       "porcentaje": round(pct, 1), "acumulado": round(acumulado, 1)})
    return salida


def comparar_tipos() -> list:
    """Tasa de falla y promedios clave por tipo de producto (L, M, H)."""
    df = _datos()
    salida = []
    for t in TIPOS_VALIDOS:
        sub = df[df["tipo"] == t]
        fallas = int(sub["falla_maquina"].sum())
        salida.append({
            "tipo": t, "calidad": NOMBRE_TIPO[t], "registros": int(len(sub)),
            "fallas": fallas, "tasa_falla_pct": round(100 * fallas / len(sub), 2),
            "torque_prom": round(float(sub["torque_nm"].mean()), 2),
            "desgaste_prom": round(float(sub["desgaste_min"].mean()), 1),
        })
    return salida


def comparar_falla_vs_normal() -> list:
    """Promedio de cada variable en equipos SIN falla vs CON falla."""
    df = _datos()
    medias = df.groupby("falla_maquina")[list(VARIABLES)].mean()
    salida = []
    for var, nombre in VARIABLES.items():
        sin, con = float(medias.loc[0, var]), float(medias.loc[1, var])
        salida.append({"variable": var, "descripcion": nombre,
                       "sin_falla": round(sin, 2), "con_falla": round(con, 2),
                       "diferencia_pct": round(100 * (con - sin) / sin, 1) if sin else None})
    return salida


def estadisticas_variable(variable: str, falla: str = "todos") -> dict:
    """Mínimo, máximo, media, mediana, percentiles y desviación de una variable.
    falla: 'todos', '0' (sin falla) o '1' (con falla)."""
    if variable not in VARIABLES:
        return {"error": f"Variable '{variable}' no válida. Opciones: {', '.join(VARIABLES)}."}
    df = _datos()
    f = str(falla).strip().lower()
    if f in ("1", "si", "sí", "con_falla", "true"):
        df, grupo = df[df["falla_maquina"] == 1], "con falla"
    elif f in ("0", "no", "sin_falla", "false"):
        df, grupo = df[df["falla_maquina"] == 0], "sin falla"
    elif f in ("todos", "", "none"):
        grupo = "todos"
    else:
        return {"error": f"Filtro de falla '{falla}' no válido. Use 'todos', '0' o '1'."}
    s = df[variable]
    return {"variable": variable, "descripcion": VARIABLES[variable], "grupo": grupo,
            "n": int(s.count()), "minimo": round(float(s.min()), 2),
            "p25": round(float(s.quantile(0.25)), 2), "mediana": round(float(s.median()), 2),
            "media": round(float(s.mean()), 2), "p75": round(float(s.quantile(0.75)), 2),
            "maximo": round(float(s.max()), 2), "desv_estandar": round(float(s.std()), 2)}


def _metricas_modelos():
    ruta = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modelos", "metricas.json")
    if not os.path.exists(ruta):
        return None, {"error": "No existe modelos/metricas.json. Ejecute: python entrenar_modelo.py"}
    with open(ruta, encoding="utf-8") as f:
        m = json.load(f)
    if "comparacion_modelos" not in m:
        return None, {"error": "Las métricas no incluyen la comparación. Vuelva a ejecutar: python entrenar_modelo.py"}
    return m, None


def comparar_modelos() -> dict:
    """CLASIFICACIÓN de la falla (0/1) en el mismo 20 % de prueba (umbral 0,5): referencia base,
    regresión logística, árbol de decisión y Random Forest."""
    m, error = _metricas_modelos()
    if error:
        return error
    filas = []
    for nombre, r in m["comparacion_modelos"].items():
        mc = r["matriz_confusion"]
        filas.append({"modelo": nombre, "recall": r["recall"], "precision": r["precision"], "f1": r["f1"],
                      "especificidad": r.get("especificidad"), "roc_auc": r["roc_auc"], "pr_auc": r.get("pr_auc"),
                      "fallas_detectadas": mc["verdaderos_positivos"], "fallas_en_prueba": r["fallas_en_prueba"],
                      "falsas_alarmas": mc["falsos_positivos"], "umbral_ajustado": r["umbral_ajustado"],
                      "f1_umbral_ajustado": r["f1_umbral_ajustado"]})
    mejor = max(filas, key=lambda x: x["f1"])
    return {"modelos": filas, "mejor_f1": mejor["modelo"], "arbol": m.get("arbol", {}).get("parametros"),
            "nota": "Mismo 20 % de prueba (2 000 registros) y umbral 0,5 para todos. La referencia siempre predice "
                    "«sin falla»: tiene 96,6 % de exactitud pero recall 0, por eso se usan recall, F1 y PR AUC. "
                    "El umbral ajustado se eligió con validación cruzada en entrenamiento, no con la prueba. "
                    "La regresión lineal no aparece aquí porque predice valores numéricos (use las herramientas "
                    "de regresión lineal)."}


MODELOS_CLASIFICACION = {"regresion_logistica": "Regresión logística", "arbol_decision": "Árbol de decisión",
                         "random_forest": "Random Forest"}


def detalle_modelo_clasificacion(modelo: str = "regresion_logistica") -> dict:
    """Detalle de un modelo de clasificación: métricas, matriz de confusión e interpretación
    (coeficientes y odds ratio de la logística, reglas del árbol o importancia del Random Forest)."""
    if modelo not in MODELOS_CLASIFICACION:
        return {"error": f"Modelo '{modelo}' no válido. Opciones: {', '.join(MODELOS_CLASIFICACION)}."}
    m, error = _metricas_modelos()
    if error:
        return error
    nombre = MODELOS_CLASIFICACION[modelo]
    r = m["comparacion_modelos"].get(nombre)
    if r is None:
        return {"error": f"No hay métricas de {nombre}. Vuelva a ejecutar: python entrenar_modelo.py"}
    salida = {"modelo": nombre, "tarea": "Clasificación: ¿fallará la máquina? (0 = sin falla, 1 = falla)",
              "metricas_prueba_umbral_0_5": {k: r.get(k) for k in ("recall", "precision", "f1", "especificidad",
                                                                   "exactitud", "roc_auc", "pr_auc")},
              "matriz_confusion": r["matriz_confusion"], "fallas_en_prueba": r["fallas_en_prueba"],
              "umbral_ajustado_validacion_cruzada": r["umbral_ajustado"],
              "f1_con_umbral_ajustado": r["f1_umbral_ajustado"],
              "sobreajuste_y_estabilidad": r.get("ajuste")}
    if modelo == "regresion_logistica":
        salida["formula"] = "p(falla) = 1 / (1 + e^(−z)), con z = β0 + β1·X1 + … + βp·Xp"
        salida["coeficientes_estandarizados"] = m.get("coeficientes_logistica", {})
        salida["como_leer"] = ("Variables estandarizadas: el coeficiente indica el efecto de subir una desviación "
                               "estándar. Odds ratio = e^coef: > 1 aumenta las probabilidades de falla, < 1 las reduce. "
                               "Es asociación, no causalidad. Torque, velocidad y potencia están "
                               "relacionadas entre sí (multicolinealidad), así que los coeficientes individuales se leen "
                               "con cautela.")
    elif modelo == "arbol_decision":
        salida["arbol"] = m.get("arbol", {})
        salida["como_leer"] = ("Cada nodo hace una pregunta sobre una variable; la rama izquierda es «sí se cumple». "
                               "Los hiperparámetros se eligieron con validación cruzada (GridSearchCV) para evitar "
                               "el sobreajuste.")
    else:
        salida["importancia_por_permutacion_prueba"] = m.get("importancia_permutacion", {})
        salida["importancia_por_impureza"] = m.get("importancia_variables", {})
        salida["estimacion_oob"] = m.get("oob")
        salida["parametros"] = m.get("modelo")
        salida["como_leer"] = ("Bosque de 200 árboles entrenados con muestras bootstrap; la probabilidad es el promedio "
                               "de los árboles. La importancia por permutación (recomendada) mide cuánto empeora el PR AUC "
                               "en prueba al desordenar cada variable; la OOB evalúa cada árbol con los registros que no "
                               "usó. Ninguna implica causalidad.")
    return salida
