"""T03 - Pruebas: cada herramienta se compara contra pandas sobre el CSV limpio.
No usan internet: cargan ai4i2020_limpio.csv e inyectan los datos."""
import pandas as pd
import pytest

from herramientas import consultas as c

CSV = pd.read_csv("ai4i2020_limpio.csv")


@pytest.fixture(autouse=True)
def datos():
    c.establecer_datos(CSV)


def test_kpis_totales():
    k = c.kpis_generales()
    assert k["registros"] == 10000
    assert k["fallas"] == 339
    assert k["tasa_falla_pct"] == 3.39


def test_kpis_por_tipo():
    assert c.kpis_generales("L")["fallas"] == 235
    assert c.kpis_generales("m")["fallas"] == 83      # acepta minúscula
    assert c.kpis_generales("H")["fallas"] == 21


def test_tipo_invalido_devuelve_error():
    assert "error" in c.kpis_generales("X")


def test_pareto_orden_y_totales():
    p = c.pareto_modos_falla()
    assert [x["modo"] for x in p] == ["HDF", "OSF", "PWF", "TWF", "RNF"]
    assert [x["casos"] for x in p] == [115, 98, 95, 46, 19]
    assert p[-1]["acumulado"] == 100.0


def test_comparar_tipos_coincide_con_pandas():
    esperado = CSV.groupby("tipo")["falla_maquina"].mean().mul(100).round(2).to_dict()
    for fila in c.comparar_tipos():
        assert fila["tasa_falla_pct"] == esperado[fila["tipo"]]


def test_falla_vs_normal_torque():
    fila = next(x for x in c.comparar_falla_vs_normal() if x["variable"] == "torque_nm")
    assert fila["con_falla"] > fila["sin_falla"]
    assert fila["con_falla"] == round(CSV[CSV.falla_maquina == 1].torque_nm.mean(), 2)


def test_estadisticas_variable():
    e = c.estadisticas_variable("desgaste_min", "1")
    assert e["n"] == 339
    assert e["media"] == round(CSV[CSV.falla_maquina == 1].desgaste_min.mean(), 2)
    assert "error" in c.estadisticas_variable("no_existe")


def test_comparar_modelos():
    r = c.comparar_modelos()
    assert [x["modelo"] for x in r["modelos"]] == [
        "Referencia (siempre «sin falla»)", "Regresión logística", "Árbol de decisión", "Random Forest"]
    ref = r["modelos"][0]
    assert ref["recall"] == 0 and ref["roc_auc"] == 0.5  # la referencia no detecta ninguna falla
    rf = next(x for x in r["modelos"] if x["modelo"] == "Random Forest")
    assert rf["fallas_detectadas"] == 57 and rf["fallas_en_prueba"] == 68
    assert r["mejor_f1"] == "Árbol de decisión"


def test_detalle_modelo_clasificacion():
    log = c.detalle_modelo_clasificacion("regresion_logistica")
    assert "torque_nm" in log["coeficientes_estandarizados"]
    assert log["metricas_prueba_umbral_0_5"]["pr_auc"] is not None
    arbol = c.detalle_modelo_clasificacion("arbol_decision")
    assert "sobreesfuerzo" in arbol["arbol"]["reglas_principales"]
    assert "error" in c.detalle_modelo_clasificacion("regresion_lineal")


def test_random_forest_permutacion_y_oob():
    rf = c.detalle_modelo_clasificacion("random_forest")
    assert "velocidad_rpm" in rf["importancia_por_permutacion_prueba"]
    oob = rf["estimacion_oob"]
    assert oob["fallas_con_estimacion_oob"] <= oob["fallas_entrenamiento"] == 271
    arbol = c.detalle_modelo_clasificacion("arbol_decision")["arbol"]["parametros"]
    assert "poda_ccp_alpha" in arbol and "minimo_para_dividir" in arbol


def test_sobreajuste_y_estabilidad():
    arbol = c.detalle_modelo_clasificacion("arbol_decision")
    aj = arbol["sobreajuste_y_estabilidad"]
    assert aj["f1_entrenamiento"] >= aj["f1_validacion_cruzada_media"] - 0.05
    assert aj["diagnostico"].startswith("Buen ajuste")
    sin_limite = arbol["arbol"]["contraste_sin_limite"]
    assert sin_limite["f1_entrenamiento"] == 1.0 and sin_limite["diagnostico"].startswith("Sobreajuste")
    assert c.detalle_modelo_clasificacion("regresion_logistica")["sobreajuste_y_estabilidad"]["diagnostico"].startswith("Subajuste")
