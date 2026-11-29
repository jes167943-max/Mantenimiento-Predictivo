"""T15 - Regresión lineal simple y múltiple: predice un VALOR NUMÉRICO (no la falla 0/1).

Validación según el curso: MAE, MSE, RMSE, R², R² ajustado, residuos y comparación
con un modelo base (DummyRegressor, que siempre predice el promedio).
Todas las cifras las calcula Python con scikit-learn."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

SEMILLA = 42

# Variables numéricas permitidas: nombre de columna -> (descripción, unidad)
VARIABLES_REGRESION = {
    "temp_aire_c": ("Temperatura del aire", "°C"),
    "temp_proceso_c": ("Temperatura del proceso", "°C"),
    "velocidad_rpm": ("Velocidad de rotación", "rpm"),
    "torque_nm": ("Torque", "Nm"),
    "desgaste_min": ("Desgaste de la herramienta", "min"),
    "potencia_w": ("Potencia", "W"),
    "delta_temp_k": ("Diferencia de temperatura", "K"),
    "sobreesfuerzo": ("Sobreesfuerzo (desgaste × torque)", "min·Nm"),
}
# Variables calculadas con una fórmula a partir de otras (riesgo de resultado trivial)
DERIVADAS = {
    "potencia_w": {"torque_nm", "velocidad_rpm"},
    "sobreesfuerzo": {"torque_nm", "desgaste_min"},
    "delta_temp_k": {"temp_aire_c", "temp_proceso_c"},
}
Y_POR_DEFECTO = "torque_nm"
X_SIMPLE_POR_DEFECTO = "velocidad_rpm"
X_MULTIPLE_POR_DEFECTO = ["velocidad_rpm", "temp_aire_c", "temp_proceso_c", "desgaste_min"]


def _datos(df=None) -> pd.DataFrame:
    if df is not None:
        return df
    from herramientas.consultas import _datos as datos_nube
    return datos_nube()


def _validar(y, x):
    opciones = ", ".join(VARIABLES_REGRESION)
    if str(y).lower().startswith(("falla", "machine", "twf", "hdf", "pwf", "osf", "rnf", "modo")):
        return ("La falla es una clase (0 = sin falla, 1 = falla): eso es CLASIFICACIÓN, no regresión lineal. "
                "Use la regresión logística, el árbol de decisión o el Random Forest (herramienta comparar_modelos "
                "o detalle_modelo_clasificacion).")
    if y not in VARIABLES_REGRESION:
        return f"Variable a predecir (y) '{y}' no válida. Opciones: {opciones}."
    if not x:
        return "Indique al menos una variable X."
    for v in x:
        if v not in VARIABLES_REGRESION:
            return f"Variable X '{v}' no válida. Opciones: {opciones}."
    if y in x:
        return "La variable a predecir no puede estar también entre las variables X."
    return None


def _advertencias(y, x):
    avisos = []
    for derivada, componentes in DERIVADAS.items():
        if (y == derivada and componentes & set(x)) or (derivada in x and y in componentes):
            avisos.append(f"{derivada} se calcula con una fórmula a partir de {', '.join(sorted(componentes))}: "
                          "el ajuste puede salir artificialmente alto (relación por construcción, no hallazgo).")
    return avisos


def _metricas(real, pred, p=None):
    r2 = float(r2_score(real, pred))
    n = len(real)
    r2a = None if p is None else 1 - (1 - r2) * (n - 1) / (n - p - 1)
    mse = float(mean_squared_error(real, pred))
    return {"mae": round(float(mean_absolute_error(real, pred)), 4), "mse": round(mse, 4),
            "rmse": round(mse ** 0.5, 4), "r2": round(r2, 4),
            "r2_ajustado": None if r2a is None else round(float(r2a), 4)}


def _vif(X: pd.DataFrame) -> dict:
    """Factor de inflación de la varianza: >5 indica multicolinealidad preocupante; >10, grave."""
    if X.shape[1] < 2:
        return {}
    vif = {}
    for col in X.columns:
        otras = X.drop(columns=col)
        r2 = LinearRegression().fit(otras, X[col]).score(otras, X[col])
        vif[col] = round(float(1 / (1 - r2)) if r2 < 0.999999 else float("inf"), 2)
    return vif


def _diagnostico_residuos(pred, residuos, rmse):
    """Residuos en 5 grupos según el valor predicho: media (sesgo / curva) y dispersión (embudo)."""
    grupos = pd.qcut(pd.Series(pred).rank(method="first"), 5, labels=False)
    tabla = pd.DataFrame({"g": grupos.values, "r": residuos}).groupby("g")["r"].agg(["mean", "std"])
    medias, desv = tabla["mean"].to_numpy(), tabla["std"].to_numpy()
    curva = bool(np.max(np.abs(medias)) > 0.30 * rmse)
    embudo = bool(np.max(desv) / max(np.min(desv), 1e-9) > 1.6)
    if curva and embudo:
        texto = "Los residuos muestran un patrón (curva) y dispersión desigual: posible no linealidad y heterocedasticidad."
    elif curva:
        texto = "Los residuos muestran un patrón curvo: la relación no es del todo lineal."
    elif embudo:
        texto = "La dispersión de los residuos cambia según el valor predicho: varianza no constante (heterocedasticidad)."
    else:
        texto = "Residuos centrados cerca de cero y sin patrón evidente."
    return {"media_residuos": round(float(np.mean(residuos)), 4),
            "media_por_quintil_de_prediccion": [round(float(v), 3) for v in medias],
            "desviacion_por_quintil_de_prediccion": [round(float(v), 3) for v in desv],
            "patron_curvo": curva, "embudo": embudo, "interpretacion": texto}


def ajustar(y, x, df=None):
    """Ajusta la regresión en el 80 % (entrenamiento) y evalúa en el 20 % (prueba).
    Devuelve (modelo, resultado) o (None, {"error": ...})."""
    x = list(dict.fromkeys(x if isinstance(x, list) else [x]))
    error = _validar(y, x)
    if error:
        return None, {"error": error}
    datos = _datos(df)[[y] + x].astype(float).dropna()
    tr, te = train_test_split(datos, test_size=0.2, random_state=SEMILLA)
    modelo = LinearRegression().fit(tr[x], tr[y])
    pred = modelo.predict(te[x])
    base = DummyRegressor(strategy="mean").fit(tr[x], tr[y]).predict(te[x])
    m = _metricas(te[y], pred, p=len(x))
    r2_tr = float(r2_score(tr[y], modelo.predict(tr[x])))
    desc_y, u_y = VARIABLES_REGRESION[y]

    coeficientes = []
    for v, b in zip(x, modelo.coef_):
        desc, u = VARIABLES_REGRESION[v]
        condicion = ", manteniendo constantes las demás variables" if len(x) > 1 else ""
        coeficientes.append({"variable": v, "coeficiente": round(float(b), 6),
                             "interpretacion": f"Por cada 1 {u} más de {desc.lower()}, {desc_y.lower()} "
                                               f"cambia en promedio {b:+.4g} {u_y}{condicion}."})
    ecuacion = f"{y} = {modelo.intercept_:.4f}" + "".join(
        f" {'+' if b >= 0 else '−'} {abs(b):.6g}·{v}" for v, b in zip(x, modelo.coef_))
    m_base = _metricas(te[y], base)
    resultado = {
        "tipo": "Regresión lineal simple" if len(x) == 1 else "Regresión lineal múltiple",
        "variable_y": y, "descripcion_y": f"{desc_y} ({u_y})", "variables_x": x,
        "ecuacion": ecuacion, "intercepto": round(float(modelo.intercept_), 4),
        "coeficientes": coeficientes,
        "registros_entrenamiento": int(len(tr)), "registros_prueba": int(len(te)),
        "metricas_prueba": m,
        "r2_entrenamiento": round(r2_tr, 4),
        "diagnostico_ajuste": ("Buen ajuste: R² similar en entrenamiento y en prueba."
                               if abs(r2_tr - m["r2"]) <= 0.05 else
                               "Posible sobreajuste: R² mucho mayor en entrenamiento que en prueba."
                               if r2_tr - m["r2"] > 0.05 else "R² mayor en prueba que en entrenamiento."),
        "modelo_base_promedio": {"mae": m_base["mae"], "rmse": m_base["rmse"], "r2": m_base["r2"]},
        "mejora_mae_vs_base_pct": round(100 * (1 - m["mae"] / m_base["mae"]), 1) if m_base["mae"] else None,
        "interpretacion_r2": f"El modelo explica el {100 * m['r2']:.1f} % de la variación de "
                             f"{desc_y.lower()} en datos de prueba.",
        "residuos": _diagnostico_residuos(pred, te[y].to_numpy() - pred, m["rmse"]),
        "vif": _vif(tr[x]),
        "advertencias": _advertencias(y, x),
        "nota": "Asociación estadística, no causalidad. Fuera del rango observado la predicción es extrapolación.",
    }
    resultado["_rangos"] = {v: (float(tr[v].min()), float(tr[v].max())) for v in x}
    return modelo, resultado


def _predecir(modelo, resultado, valores):
    x = resultado["variables_x"]
    faltan = [v for v in x if v not in (valores or {})]
    if faltan:
        return {"error": f"Para predecir faltan valores de: {', '.join(faltan)}."}
    fila = pd.DataFrame([{v: float(valores[v]) for v in x}])
    fuera = [v for v in x if not resultado["_rangos"][v][0] <= fila[v].iloc[0] <= resultado["_rangos"][v][1]]
    salida = {"valores": {v: float(valores[v]) for v in x},
              "prediccion": round(float(modelo.predict(fila)[0]), 3),
              "unidad": VARIABLES_REGRESION[resultado["variable_y"]][1]}
    if fuera:
        salida["advertencia"] = f"Valores fuera del rango de entrenamiento ({', '.join(fuera)}): extrapolación."
    return salida


def _publico(resultado):
    return {k: v for k, v in resultado.items() if not k.startswith("_")}


def regresion_lineal_simple(y: str = Y_POR_DEFECTO, x: str = X_SIMPLE_POR_DEFECTO,
                            valor_x: float = None, df=None) -> dict:
    """Una variable X para predecir una variable numérica y: y = β0 + β1·X."""
    if isinstance(x, list):
        if len(x) != 1:
            return {"error": "La regresión lineal simple usa una sola variable X; use la múltiple."}
        x = x[0]
    modelo, r = ajustar(y, [x], df)
    if modelo is None:
        return r
    if valor_x is not None:
        r["prediccion"] = _predecir(modelo, r, {x: valor_x})
    return _publico(r)


def regresion_lineal_multiple(y: str = Y_POR_DEFECTO, x: list = None, valores: dict = None, df=None) -> dict:
    """Varias X: y = β0 + β1·X1 + … + βp·Xp. Incluye VIF y la comparación con
    el modelo base y con la regresión simple de la primera X."""
    x = x or list(X_MULTIPLE_POR_DEFECTO)
    if isinstance(x, str):
        x = [v.strip() for v in x.split(",") if v.strip()]
    if len(x) < 2:
        return {"error": "La regresión lineal múltiple necesita al menos dos variables X."}
    modelo, r = ajustar(y, x, df)
    if modelo is None:
        return r
    comp = comparar_regresiones(y, x[0], x, df=df)
    r["comparacion"], r["conclusion"] = comp["comparacion"], comp["conclusion"]
    if valores:
        r["prediccion"] = _predecir(modelo, r, valores)
    return _publico(r)


def _no_lineales(y, x, df=None):
    """Árbol de regresión y Random Forest regresor con las mismas X y la misma división (curso:
    el árbol y el Random Forest también hacen regresión). Se valida con MAE, RMSE y R²."""
    datos = _datos(df)[[y] + x].astype(float).dropna()
    tr, te = train_test_split(datos, test_size=0.2, random_state=SEMILLA)
    modelos = {"Árbol de regresión": DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=SEMILLA),
               "Random Forest regresor": RandomForestRegressor(n_estimators=100, min_samples_leaf=10,
                                                               random_state=SEMILLA, n_jobs=-1)}
    filas = []
    for nombre, m in modelos.items():
        pred = m.fit(tr[x], tr[y]).predict(te[x])
        filas.append({"modelo": nombre, "variables_x": list(x), **_metricas(te[y], pred), "r2_ajustado": None})
    return filas


def comparar_regresiones(y: str = Y_POR_DEFECTO, x_simple: str = X_SIMPLE_POR_DEFECTO,
                         x_multiple: list = None, df=None, incluir_no_lineales: bool = True) -> dict:
    """Modelo base (promedio) vs. lineal simple vs. lineal múltiple (y, si se pide, árbol de regresión
    y Random Forest regresor con las mismas X de la múltiple), en el mismo 20 % de prueba."""
    x_multiple = x_multiple or list(X_MULTIPLE_POR_DEFECTO)
    _, simple = ajustar(y, [x_simple], df)
    if "error" in simple:
        return simple
    _, multiple = ajustar(y, x_multiple, df)
    if "error" in multiple:
        return multiple
    b = simple["modelo_base_promedio"]
    filas = [
        {"modelo": "Base (predice el promedio)", "variables_x": [], **b, "r2_ajustado": None},
        {"modelo": "Lineal simple", "variables_x": simple["variables_x"], **simple["metricas_prueba"]},
        {"modelo": "Lineal múltiple", "variables_x": multiple["variables_x"], **multiple["metricas_prueba"]},
    ]
    if incluir_no_lineales:
        filas += _no_lineales(y, x_multiple, df)
    ganancia = multiple["metricas_prueba"]["r2"] - simple["metricas_prueba"]["r2"]
    conclusion_nl = ""
    if incluir_no_lineales:
        rf = filas[-1]
        mejora = rf["r2"] - multiple["metricas_prueba"]["r2"]
        conclusion_nl = (f" El Random Forest regresor obtiene R² = {rf['r2']:.4f} "
                         + (f"({mejora:+.4f} frente a la lineal múltiple): la relación tiene una parte no lineal "
                            "que la recta no capta." if mejora >= 0.01 else
                            "(similar a la lineal): la relación es básicamente lineal."))
    return {"variable_y": y, "descripcion_y": simple["descripcion_y"], "comparacion": filas,
            "ecuacion_simple": simple["ecuacion"], "ecuacion_multiple": multiple["ecuacion"],
            "residuos_simple": simple["residuos"]["interpretacion"],
            "conclusion": (f"La regresión múltiple mejora el R² en {ganancia:+.4f} respecto de la simple."
                           if abs(ganancia) >= 0.005 else
                           f"Agregar {', '.join(VARIABLES_REGRESION[v][0].lower() for v in x_multiple[1:])} prácticamente no mejora el R² "
                           f"({ganancia:+.4f}): esas variables casi no explican {VARIABLES_REGRESION[y][0].lower()}.")
                          + conclusion_nl}
