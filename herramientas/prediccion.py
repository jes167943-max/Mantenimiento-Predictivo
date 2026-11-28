"""T05 - Predicción de falla (modelo Random Forest) + diagnóstico explicable
por reglas físicas de los modos de falla del conjunto AI4I 2020."""
import math
import os
from functools import lru_cache

import joblib
import pandas as pd

RUTA_MODELO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "modelos", "modelo.pkl")

LIMITE_OSF = {"L": 11000, "M": 12000, "H": 13000}
# Rango físico aceptado (fuera de esto se rechaza el dato)
RANGOS = {"temp_aire_c": (10, 45), "temp_proceso_c": (10, 55),
          "velocidad_rpm": (500, 3500), "torque_nm": (0, 100), "desgaste_min": (0, 300)}
# Rango observado en los datos de entrenamiento (fuera de esto se advierte)
RANGO_DATOS = {"temp_aire_c": (22.15, 31.35), "temp_proceso_c": (32.55, 40.65),
               "velocidad_rpm": (1168, 2886), "torque_nm": (3.8, 76.6), "desgaste_min": (0, 253)}


RUTA_MODELOS = os.path.join(os.path.dirname(RUTA_MODELO), "modelos.pkl")


@lru_cache(maxsize=2)
def _leer_pkl(ruta, fecha_archivo):
    """La fecha de modificación es parte de la clave: si el archivo cambia (nuevo entrenamiento
    subido con git push), se vuelve a leer sin reiniciar la app."""
    return joblib.load(ruta)


def _cargar_modelos():
    """Modelos de clasificación comparados: regresión logística, árbol de decisión y Random Forest."""
    if not os.path.exists(RUTA_MODELOS):
        return None
    return _leer_pkl(RUTA_MODELOS, os.path.getmtime(RUTA_MODELOS))


def _probabilidad(modelo, X):
    return float(modelo.predict_proba(X)[0, 1])


def _cargar_modelo():
    if not os.path.exists(RUTA_MODELO):
        raise FileNotFoundError("No existe modelos/modelo.pkl. Ejecute: python entrenar_modelo.py")
    return _leer_pkl(RUTA_MODELO, os.path.getmtime(RUTA_MODELO))


def _validar(tipo, valores: dict):
    t = str(tipo).strip().upper()
    if t not in LIMITE_OSF:
        return None, f"Tipo '{tipo}' no válido. Use L (Baja), M (Media) o H (Alta)."
    for nombre, (lo, hi) in RANGOS.items():
        try:
            v = float(valores[nombre])
        except (TypeError, ValueError):
            return None, f"El valor de '{nombre}' no es numérico."
        if not lo <= v <= hi:
            return None, f"'{nombre}' = {v} está fuera del rango físico aceptado ({lo} a {hi})."
    return t, None


def calcular_derivadas(tipo, temp_aire_c, temp_proceso_c, velocidad_rpm, torque_nm, desgaste_min):
    return {
        "delta_temp_k": round(temp_proceso_c - temp_aire_c, 2),
        "potencia_w": round(torque_nm * velocidad_rpm * 2 * math.pi / 60, 1),
        "sobreesfuerzo": round(desgaste_min * torque_nm, 1),
        "limite_sobreesfuerzo": LIMITE_OSF[tipo],
    }


def diagnosticar_modo(tipo, temp_aire_c, temp_proceso_c, velocidad_rpm, torque_nm, desgaste_min):
    """Evalúa las reglas físicas de cada modo de falla y explica el resultado."""
    d = calcular_derivadas(tipo, temp_aire_c, temp_proceso_c, velocidad_rpm, torque_nm, desgaste_min)
    hdf = d["delta_temp_k"] < 8.6 and velocidad_rpm < 1380
    pwf = d["potencia_w"] < 3500 or d["potencia_w"] > 9000
    osf = d["sobreesfuerzo"] > d["limite_sobreesfuerzo"]
    twf = desgaste_min >= 200
    return [
        {"modo": "HDF", "nombre": "Falla por disipación de calor", "activo": hdf,
         "explicacion": f"ΔT = {d['delta_temp_k']} K (límite < 8.6) y velocidad = {velocidad_rpm:.0f} rpm (límite < 1380)",
         "accion": "Aumentar la velocidad por encima de 1380 rpm o mejorar la refrigeración para que ΔT ≥ 8.6 K."},
        {"modo": "PWF", "nombre": "Falla de potencia", "activo": pwf,
         "explicacion": f"Potencia = {d['potencia_w']:.0f} W (rango seguro 3500 – 9000 W)",
         "accion": "Ajustar torque o velocidad para que la potencia quede entre 3500 y 9000 W."},
        {"modo": "OSF", "nombre": "Falla por sobreesfuerzo", "activo": osf,
         "explicacion": f"Desgaste × torque = {d['sobreesfuerzo']:.0f} (límite tipo {tipo}: {d['limite_sobreesfuerzo']})",
         "accion": "Reducir el torque o reemplazar la herramienta desgastada."},
        {"modo": "TWF", "nombre": "Falla por desgaste de herramienta", "activo": twf,
         "explicacion": f"Desgaste = {desgaste_min:.0f} min (zona de riesgo desde 200 min)",
         "accion": "Programar el cambio de herramienta antes de llegar a 200 min de uso."},
    ]


def predecir_falla(tipo, temp_aire_c, temp_proceso_c, velocidad_rpm, torque_nm, desgaste_min) -> dict:
    """Probabilidad de falla (modelo) + modos activados (reglas) + nivel de riesgo."""
    valores = {"temp_aire_c": temp_aire_c, "temp_proceso_c": temp_proceso_c,
               "velocidad_rpm": velocidad_rpm, "torque_nm": torque_nm, "desgaste_min": desgaste_min}
    t, error = _validar(tipo, valores)
    if error:
        return {"error": error}
    ta, tp, rpm, tq, dm = (float(valores[k]) for k in
                           ("temp_aire_c", "temp_proceso_c", "velocidad_rpm", "torque_nm", "desgaste_min"))

    d = calcular_derivadas(t, ta, tp, rpm, tq, dm)
    paquete = _cargar_modelo()
    fila = {"temp_aire_k": ta + 273.15, "temp_proceso_k": tp + 273.15, "velocidad_rpm": rpm,
            "torque_nm": tq, "desgaste_min": dm, "delta_temp_k": d["delta_temp_k"],
            "potencia_w": d["potencia_w"], "sobreesfuerzo": d["sobreesfuerzo"],
            "tipo_L": int(t == "L"), "tipo_M": int(t == "M"), "tipo_H": int(t == "H")}
    X = pd.DataFrame([fila])[paquete["variables"]]
    prob = float(paquete["modelo"].predict_proba(X)[0, 1]) * 100

    comparacion = {}
    paquete_todos = _cargar_modelos()
    if paquete_todos:
        Xc = pd.DataFrame([fila])[paquete_todos["variables"]]
        comparacion = {n: round(_probabilidad(m, Xc) * 100, 1) for n, m in paquete_todos["modelos"].items()}

    diagnostico = diagnosticar_modo(t, ta, tp, rpm, tq, dm)
    reglas_criticas = [m["modo"] for m in diagnostico if m["activo"] and m["modo"] != "TWF"]

    if reglas_criticas or prob > 70:
        nivel = "ALTO"
    elif prob >= 30 or any(m["activo"] for m in diagnostico):
        nivel = "MEDIO"
    else:
        nivel = "BAJO"

    advertencias = [f"{k} = {valores[k]} está fuera del rango de los datos de entrenamiento "
                    f"({lo} a {hi}); la predicción es una extrapolación."
                    for k, (lo, hi) in RANGO_DATOS.items() if not lo <= float(valores[k]) <= hi]

    return {
        "entradas": {"tipo": t, **{k: float(v) for k, v in valores.items()}},
        "variables_derivadas": d,
        "probabilidad_falla_pct": round(prob, 1),
        "modelo_principal": "Random Forest",
        "probabilidad_por_modelo_pct": comparacion,
        "nivel_riesgo": nivel,
        "criterio_nivel": "ALTO si se activa una regla HDF/PWF/OSF o la probabilidad > 70 %; "
                          "MEDIO si la probabilidad está entre 30 y 70 % o el desgaste ≥ 200 min; "
                          "BAJO en otro caso.",
        "modos_activados": [m["modo"] for m in diagnostico if m["activo"]],
        "diagnostico": diagnostico,
        "acciones": [m["accion"] for m in diagnostico if m["activo"]] or
                    ["Operación dentro de parámetros normales: continuar con el monitoreo."],
        "advertencias": advertencias,
    }
