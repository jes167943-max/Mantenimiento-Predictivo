"""T07 - Pruebas del bucle del agente con un cliente simulado (sin usar Groq)."""
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

import agente
from herramientas import consultas


@pytest.fixture(autouse=True)
def datos():
    consultas.establecer_datos(pd.read_csv("ai4i2020_limpio.csv"))


def _llamada(nombre, args, id_="c1"):
    return NS(id=id_, function=NS(name=nombre, arguments=json.dumps(args)))


class ClienteFalso:
    """Devuelve en orden las respuestas preparadas y guarda lo que recibió."""
    def __init__(self, respuestas):
        self.respuestas, self.recibido = list(respuestas), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.recibido.append(kw)
        msg = self.respuestas.pop(0)
        return NS(choices=[NS(message=msg)])


def test_usa_herramienta_y_responde():
    cliente = ClienteFalso([
        NS(content=None, tool_calls=[_llamada("kpis_generales", {})]),
        NS(content="La tasa de falla es 3.39 %.", tool_calls=None)])
    r = agente.consultar_agente("¿Cuál es la tasa de falla?", cliente=cliente)
    assert r["respuesta"] == "La tasa de falla es 3.39 %."
    assert r["trazas"][0]["herramienta"] == "kpis_generales"
    assert r["trazas"][0]["resultado"]["fallas"] == 339
    # el system prompt se envía siempre como primer mensaje
    assert cliente.recibido[0]["messages"][0]["role"] == "system"


def test_limite_de_vueltas():
    cliente = ClienteFalso([NS(content=None, tool_calls=[_llamada("comparar_tipos", {})])
                            for _ in range(agente.MAX_VUELTAS)])
    r = agente.consultar_agente("bucle", cliente=cliente)
    assert r["vueltas"] == agente.MAX_VUELTAS and "límite" in r["respuesta"]


def test_herramienta_inexistente_y_json_invalido():
    assert "error" in agente.ejecutar_herramienta("borrar_todo", "{}")
    assert "error" in agente.ejecutar_herramienta("kpis_generales", "{no es json")
    assert "error" in agente.ejecutar_herramienta("kpis_generales", '{"x": 1}')


def test_bloqueo_de_telegram():
    cliente = ClienteFalso([
        NS(content=None, tool_calls=[_llamada("enviar_telegram", {"mensaje": "hola"})]),
        NS(content="No se pudo enviar.", tool_calls=None)])
    r = agente.consultar_agente("envía", cliente=cliente, permitir_telegram=False)
    assert r["trazas"][0]["ok"] is False


def test_catalogo_coincide_con_funciones():
    nombres = {h["function"]["name"] for h in agente.HERRAMIENTAS}
    assert nombres == set(agente.FUNCIONES)


def test_error_del_modelo_no_rompe():
    class ClienteRoto:
        chat = NS(completions=NS(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("caído"))))
    r = agente.consultar_agente("hola", cliente=ClienteRoto())
    assert r.get("error") is True and "caído" in r["respuesta"]


def test_parametro_vacio_se_ignora():
    r = agente.ejecutar_herramienta("comparar_tipos", '{"": ""}')
    assert isinstance(r, list) and r[0]["tipo"] == "L"


def test_pdf_ignora_texto_inventado_por_el_modelo():
    r = agente.ejecutar_herramienta(
        "generar_pdf", '{"pregunta": "x", "conclusiones": "el 70 % de las fallas son HDF"}')
    assert "ruta" in r
    esquema = next(h for h in agente.HERRAMIENTAS if h["function"]["name"] == "generar_pdf")
    assert list(esquema["function"]["parameters"]["properties"]) == ["pregunta"]


def test_regresion_ignora_valores_inventados():
    """Caso real: el modelo inventó valores (5000 rpm, 200 °C) que el usuario no escribió."""
    inventado = {"y": "torque_nm", "x": ["velocidad_rpm", "temp_aire_c", "temp_proceso_c", "desgaste_min"],
                 "valores": {"velocidad_rpm": 5000, "temp_aire_c": 25, "temp_proceso_c": 200, "desgaste_min": 10}}
    cliente = ClienteFalso([NS(content=None, tool_calls=[_llamada("regresion_lineal_multiple", inventado)]),
                            NS(content="listo", tool_calls=None)])
    r = agente.consultar_agente("Haz una regresión lineal múltiple del torque", cliente=cliente)
    res = r["trazas"][0]["resultado"]
    assert "prediccion" not in res and "aviso_valores" in res
    assert res["metricas_prueba"]["r2"] > 0.7


def test_regresion_acepta_valores_del_usuario():
    cliente = ClienteFalso([NS(content=None, tool_calls=[_llamada(
        "regresion_lineal_simple", {"y": "torque_nm", "x": "velocidad_rpm", "valor_x": 1500})]),
        NS(content="listo", tool_calls=None)])
    r = agente.consultar_agente("¿Qué torque se espera a 1500 rpm?", cliente=cliente)
    assert 30 < r["trazas"][0]["resultado"]["prediccion"]["prediccion"] < 50


def test_herramientas_obligatorias_segun_la_pregunta():
    """Caso real: el agente explicó la logística y el árbol con teoría, sin consultar los modelos."""
    h = agente._herramientas_obligatorias(
        "Explícame la regresión logística y el árbol de decisión, y dime qué torque se espera a 1500 rpm "
        "según la regresión lineal simple")
    assert any("regresion_logistica" in x for x in h) and any("arbol_decision" in x for x in h)
    assert "regresion_lineal_simple" in h
    assert "regresion_lineal_multiple" in agente._herramientas_obligatorias("luego una regresión múltiple")
    cliente = ClienteFalso([NS(content="ok", tool_calls=None)])
    agente.consultar_agente("Explícame el árbol de decisión", cliente=cliente)
    sistema = [m["content"] for m in cliente.recibido[0]["messages"] if m["role"] == "system"]
    assert any("arbol_decision" in t for t in sistema)
