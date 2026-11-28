"""T03 - Herramientas de consulta: KPIs, Pareto de modos de falla y comparaciones.

Regla: si un parámetro es inválido se devuelve {"error": ...}; nunca se reemplaza
en silencio por un valor por defecto.
"""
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
