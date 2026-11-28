"""Regresión lineal simple y múltiple (predicción de valores numéricos)."""
import pandas as pd
import pytest

from herramientas import regresion as rg

DF = pd.read_csv("ai4i2020_limpio.csv")


def test_regresion_simple_torque_velocidad():
    r = rg.regresion_lineal_simple("torque_nm", "velocidad_rpm", df=DF)
    assert r["tipo"] == "Regresión lineal simple"
    assert r["coeficientes"][0]["coeficiente"] < 0          # más velocidad, menos torque
    assert 0.70 < r["metricas_prueba"]["r2"] < 0.80
    assert r["metricas_prueba"]["mae"] < r["modelo_base_promedio"]["mae"]  # supera al modelo base
    assert r["registros_entrenamiento"] == 8000 and r["registros_prueba"] == 2000


def test_rmse_es_raiz_del_mse():
    m = rg.regresion_lineal_simple(df=DF)["metricas_prueba"]
    assert m["rmse"] == pytest.approx(m["mse"] ** 0.5, abs=1e-3)


def test_prediccion_y_extrapolacion():
    r = rg.regresion_lineal_simple("torque_nm", "velocidad_rpm", valor_x=1500, df=DF)
    assert 30 < r["prediccion"]["prediccion"] < 50
    fuera = rg.regresion_lineal_simple("torque_nm", "velocidad_rpm", valor_x=5000, df=DF)
    assert "advertencia" in fuera["prediccion"]


def test_regresion_multiple():
    r = rg.regresion_lineal_multiple("torque_nm", ["velocidad_rpm", "temp_aire_c", "desgaste_min"], df=DF)
    assert r["tipo"] == "Regresión lineal múltiple"
    assert r["metricas_prueba"]["r2_ajustado"] <= r["metricas_prueba"]["r2"]
    assert set(r["vif"]) == {"velocidad_rpm", "temp_aire_c", "desgaste_min"}
    assert [f["modelo"] for f in r["comparacion"]] == ["Base (predice el promedio)", "Lineal simple", "Lineal múltiple",
                                                      "Árbol de regresión", "Random Forest regresor"]
    # el torque depende de la velocidad de forma no lineal: el Random Forest regresor supera a la recta
    assert r["comparacion"][-1]["r2"] > r["comparacion"][2]["r2"]


def test_validaciones():
    assert "CLASIFICACIÓN" in rg.regresion_lineal_simple("falla_maquina", "torque_nm", df=DF)["error"]
    assert "error" in rg.regresion_lineal_simple("torque_nm", "torque_nm", df=DF)
    assert "error" in rg.regresion_lineal_multiple("torque_nm", ["velocidad_rpm"], df=DF)
    assert rg.regresion_lineal_simple("potencia_w", "torque_nm", df=DF)["advertencias"]  # variable derivada
