"""T05 - Pruebas del modelo y del diagnóstico por reglas."""
import pandas as pd

from herramientas.prediccion import diagnosticar_modo, predecir_falla

CSV = pd.read_csv("ai4i2020_limpio.csv")


def test_operacion_normal_es_riesgo_bajo():
    r = predecir_falla("M", 25, 35, 1500, 40, 50)
    assert r["nivel_riesgo"] == "BAJO"
    assert r["modos_activados"] == []


def test_hdf_se_detecta():
    r = predecir_falla("L", 30, 37, 1300, 50, 100)      # ΔT = 7 K y 1300 rpm
    assert "HDF" in r["modos_activados"] and r["nivel_riesgo"] == "ALTO"


def test_pwf_se_detecta():
    r = predecir_falla("M", 25, 35, 1400, 70, 50)       # 70 Nm · 1400 rpm ≈ 10 263 W
    assert "PWF" in r["modos_activados"]


def test_osf_depende_del_tipo():
    # desgaste 200 × torque 58 = 11 600: supera el límite de L (11 000) pero no el de H (13 000)
    assert "OSF" in predecir_falla("L", 25, 35, 1500, 58, 200)["modos_activados"]
    assert "OSF" not in predecir_falla("H", 25, 35, 1500, 58, 200)["modos_activados"]


def test_entradas_invalidas_devuelven_error():
    assert "error" in predecir_falla("X", 25, 35, 1500, 40, 50)
    assert "error" in predecir_falla("L", 25, 35, 9000, 40, 50)


def test_reglas_reproducen_las_etiquetas_del_dataset():
    # Se excluyen los registros con ΔT exactamente 8.6 K: en el dataset original su
    # etiqueta HDF depende de errores de redondeo de punto flotante (12 de 15 casos).
    frontera = (CSV.temp_proceso_c - CSV.temp_aire_c).round(2) == 8.6
    datos = CSV[~frontera]
    for modo in ("HDF", "PWF", "OSF"):
        activos = datos.apply(lambda r: next(m["activo"] for m in diagnosticar_modo(
            r.tipo, r.temp_aire_c, r.temp_proceso_c, r.velocidad_rpm, r.torque_nm, r.desgaste_min)
            if m["modo"] == modo), axis=1)
        assert (activos == (datos[modo.lower()] == 1)).all(), modo


def test_modelos_de_clasificacion_en_la_prediccion():
    r = predecir_falla("L", 30, 37, 1300, 50, 100)
    assert set(r["probabilidad_por_modelo_pct"]) == {
        "Regresión logística", "Árbol de decisión", "Random Forest"}
    assert r["probabilidad_por_modelo_pct"]["Random Forest"] == r["probabilidad_falla_pct"]
    assert all(0 <= v <= 100 for v in r["probabilidad_por_modelo_pct"].values())
