"""T06 - Pruebas de gráficos, PDF y validaciones de Telegram (sin conexión)."""
import os

import pandas as pd
import pytest

import config
from herramientas import consultas as c
from herramientas import reportes as r


@pytest.fixture(autouse=True)
def datos():
    c.establecer_datos(pd.read_csv("ai4i2020_limpio.csv"))


@pytest.mark.parametrize("tipo", r.GRAFICOS)
def test_cada_grafico_se_genera(tipo):
    res = r.generar_grafico(tipo)
    assert os.path.exists(res["ruta"]) and os.path.getsize(res["ruta"]) > 5000


def test_grafico_invalido():
    assert "error" in r.generar_grafico("torta")


def test_pdf_se_genera():
    res = r.generar_pdf("Prueba automática")
    assert os.path.exists(res["ruta"]) and os.path.getsize(res["ruta"]) > 10000


def test_telegram_rechaza_archivos_fuera_de_outputs(monkeypatch):
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "1")
    assert "error" in r.enviar_telegram("hola", ".env")


def test_telegram_sin_credenciales(monkeypatch):
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    assert "error" in r.enviar_telegram("hola")


def test_hallazgos_usan_cifras_reales():
    h = r.hallazgos_principales()
    assert "HDF, OSF y PWF" in h[0] and "82.6 %" in h[0]
    assert "tipo L" in h[1] and "3.92 %" in h[1]
