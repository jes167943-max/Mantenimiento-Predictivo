"""T07 - Agente de IA: Groq (openai/gpt-oss-20b) + tool calling local.

El modelo SOLO decide qué herramienta usar y redacta; Python consulta y calcula.
Bucle limitado a MAX_VUELTAS y con traza real de cada herramienta ejecutada."""
import json
import re

import config
from herramientas import consultas, prediccion, regresion, reportes
from prompts.sistema import SYSTEM_PROMPT

MAX_VUELTAS = 6


def _fn(nombre, descripcion, propiedades=None, requeridos=None):
    return {"type": "function", "function": {
        "name": nombre, "description": descripcion,
        "parameters": {"type": "object", "properties": propiedades or {},
                       "required": requeridos or []}}}


_TIPO = {"type": "string", "description": "L, M, H o 'todos'"}
_VAR_REG = {"type": "string", "enum": list(regresion.VARIABLES_REGRESION)}
HERRAMIENTAS = [
    _fn("kpis_generales", "Registros, fallas, tasa de falla (%) y promedios de operación. "
        "Opcionalmente filtrado por tipo de producto.", {"tipo": _TIPO}),
    _fn("pareto_modos_falla", "Casos por modo de falla (HDF, OSF, PWF, TWF, RNF) ordenados, "
        "con porcentaje y porcentaje acumulado.", {"tipo": _TIPO}),
    _fn("comparar_tipos", "Tasa de falla, torque y desgaste promedio por tipo de producto L, M, H."),
    _fn("comparar_falla_vs_normal", "Promedio de cada variable en equipos con falla vs. sin falla."),
    _fn("estadisticas_variable", "Mínimo, máximo, media, mediana, percentiles y desviación de una variable.",
        {"variable": {"type": "string", "enum": list(consultas.VARIABLES)},
         "falla": {"type": "string", "description": "'todos', '0' (sin falla) o '1' (con falla)"}},
        ["variable"]),
    _fn("comparar_modelos", "CLASIFICACIÓN de la falla (0/1): compara la referencia base, la regresión "
        "logística, el árbol de decisión y el Random Forest (recall, precisión, F1, especificidad, ROC AUC, "
        "PR AUC, fallas detectadas y falsas alarmas) en el mismo conjunto de prueba."),
    _fn("detalle_modelo_clasificacion", "Detalle de UN modelo de clasificación: métricas, matriz de confusión, "
        "umbral ajustado y su interpretación (coeficientes y odds ratio de la regresión logística, reglas e "
        "hiperparámetros del árbol de decisión, o importancia de variables del Random Forest).",
        {"modelo": {"type": "string", "enum": list(consultas.MODELOS_CLASIFICACION)}}, ["modelo"]),
    _fn("regresion_lineal_simple", "REGRESIÓN LINEAL SIMPLE (una X) para predecir una variable NUMÉRICA: "
        "ecuación y = β0 + β1·X, interpretación de la pendiente, MAE, MSE, RMSE, R², diagnóstico de residuos "
        "y comparación con el modelo base (promedio). Si se da valor_x, predice y para ese valor.",
        {"y": _VAR_REG, "x": _VAR_REG,
         "valor_x": {"type": "number", "description": "SOLO si el usuario escribió un valor de X para "
                                                     "predecir; nunca lo inventes"}}, ["y", "x"]),
    _fn("regresion_lineal_multiple", "REGRESIÓN LINEAL MÚLTIPLE (varias X) para predecir una variable NUMÉRICA: "
        "ecuación, coeficientes (efecto manteniendo las demás constantes), MAE, RMSE, R², R² ajustado, VIF "
        "(multicolinealidad), residuos y comparación base vs. simple vs. múltiple. Si se dan valores, predice y.",
        {"y": _VAR_REG,
         "x": {"type": "array", "items": _VAR_REG, "description": "Dos o más variables X"},
         "valores": {"type": "object", "description": "SOLO si el usuario escribió los valores: "
                                                     "{variable_x: valor}; nunca los inventes"}},
        ["y", "x"]),
    _fn("grafico_regresion", "Crea el gráfico PNG de una regresión lineal (recta o real vs. predicho, y "
        "residuos) y devuelve su ruta; queda como último gráfico para el PDF o Telegram.",
        {"y": _VAR_REG, "x": {"type": "array", "items": _VAR_REG}}, ["y", "x"]),
    _fn("predecir_falla", "Probabilidad de falla (Random Forest, regresión logística y árbol de decisión), nivel de riesgo, "
        "modos de falla activados y acciones recomendadas para unas condiciones de operación.",
        {"tipo": {"type": "string", "enum": ["L", "M", "H"]},
         "temp_aire_c": {"type": "number", "description": "Temperatura del aire en °C"},
         "temp_proceso_c": {"type": "number", "description": "Temperatura del proceso en °C"},
         "velocidad_rpm": {"type": "number"}, "torque_nm": {"type": "number"},
         "desgaste_min": {"type": "number"}},
        ["tipo", "temp_aire_c", "temp_proceso_c", "velocidad_rpm", "torque_nm", "desgaste_min"]),
    _fn("generar_grafico", "Crea un gráfico PNG y devuelve su ruta.",
        {"tipo_grafico": {"type": "string", "enum": list(reportes.GRAFICOS)}}, ["tipo_grafico"]),
    _fn("generar_pdf", "Crea el reporte ejecutivo PDF (indicadores, Pareto, tasa por tipo, "
        "métricas del modelo, último gráfico y hallazgos calculados por Python) y devuelve su ruta.",
        {"pregunta": {"type": "string", "description": "Consulta del usuario"}}, ["pregunta"]),
    _fn("enviar_telegram", "Envía un mensaje y opcionalmente un archivo (ruta devuelta por "
        "generar_pdf o generar_grafico) al Telegram del usuario.",
        {"mensaje": {"type": "string"}, "ruta_archivo": {"type": "string"}}, ["mensaje"]),
]

FUNCIONES = {
    "kpis_generales": consultas.kpis_generales,
    "pareto_modos_falla": consultas.pareto_modos_falla,
    "comparar_tipos": consultas.comparar_tipos,
    "comparar_falla_vs_normal": consultas.comparar_falla_vs_normal,
    "estadisticas_variable": consultas.estadisticas_variable,
    "comparar_modelos": consultas.comparar_modelos,
    "detalle_modelo_clasificacion": consultas.detalle_modelo_clasificacion,
    "regresion_lineal_simple": regresion.regresion_lineal_simple,
    "regresion_lineal_multiple": regresion.regresion_lineal_multiple,
    "grafico_regresion": reportes.grafico_regresion,
    "predecir_falla": prediccion.predecir_falla,
    "generar_grafico": reportes.generar_grafico,
    # Si el modelo intenta agregar texto propio al PDF (p. ej. "conclusiones"), se descarta:
    # el reporte solo contiene cifras y hallazgos calculados por Python.
    "generar_pdf": lambda pregunta="", **_ignorado: reportes.generar_pdf(pregunta),
    "enviar_telegram": reportes.enviar_telegram,
}


def ejecutar_herramienta(nombre: str, argumentos: str, funciones=None):
    """Ejecuta una herramienta con los argumentos (texto JSON) que propuso el modelo."""
    funciones = funciones or FUNCIONES
    if nombre not in funciones:
        return {"error": f"La herramienta '{nombre}' no existe."}
    try:
        args = json.loads(argumentos or "{}")
        if not isinstance(args, dict):
            raise ValueError
        args = {k: v for k, v in args.items() if str(k).strip()}  # el modelo a veces envía {"": ""}
    except (json.JSONDecodeError, ValueError):
        return {"error": "Los argumentos no son un JSON válido."}
    try:
        return funciones[nombre](**args)
    except TypeError as e:
        return {"error": f"Parámetros inválidos para {nombre}: {e}"}
    except Exception as e:
        return {"error": f"La herramienta {nombre} falló: {e.__class__.__name__}: {e}"}


def _numeros(texto: str) -> set:
    """Números escritos por el usuario (admite coma o punto decimal)."""
    return {round(float(n.replace(",", ".")), 6) for n in re.findall(r"-?\d+(?:[.,]\d+)?", texto or "")}


def _solo_valores_del_usuario(funcion, texto_usuario: str, campo: str):
    """Envuelve una herramienta de regresión: descarta los valores para predecir que el
    modelo de lenguaje propuso pero que el usuario NO escribió (evita cifras inventadas)."""
    permitidos = _numeros(texto_usuario)

    def envoltura(**args):
        valor = args.get(campo)
        if valor in (None, "", {}):
            args.pop(campo, None)
            return funcion(**args)
        candidatos = valor.values() if isinstance(valor, dict) else [valor]
        try:
            inventados = [v for v in candidatos if round(float(v), 6) not in permitidos]
        except (TypeError, ValueError):
            inventados = list(candidatos)
        if inventados:
            args.pop(campo)
            resultado = funcion(**args)
            if isinstance(resultado, dict):
                resultado["aviso_valores"] = ("Se ignoraron valores para predecir que el usuario no indicó; "
                                              "no reporte ninguna predicción. Si la quiere, pídale los valores.")
            return resultado
        return funcion(**args)
    return envoltura


# Palabras de la pregunta -> herramientas que el agente DEBE consultar antes de responder
_RUTAS = [
    (r"log[ií]stic", "detalle_modelo_clasificacion(modelo='regresion_logistica')"),
    (r"[áa]rbol", "detalle_modelo_clasificacion(modelo='arbol_decision')"),
    (r"random\s*forest|bosque", "detalle_modelo_clasificacion(modelo='random_forest')"),
    (r"m[uú]ltiple", "regresion_lineal_multiple"),
    (r"regresi[oó]n\s+lineal(?!\s+m[uú]ltiple)|lineal\s+simple", "regresion_lineal_simple"),
    (r"compar\w*\s+(los\s+)?modelos", "comparar_modelos"),
]


def _herramientas_obligatorias(pregunta: str) -> list:
    texto = (pregunta or "").lower()
    return list(dict.fromkeys(h for patron, h in _RUTAS if re.search(patron, texto)))


def _crear_cliente():
    from groq import Groq
    if not config.GROQ_API_KEY:
        raise RuntimeError("Falta GROQ_API_KEY en el .env o en los Secrets.")
    return Groq(api_key=config.GROQ_API_KEY)


def consultar_agente(pregunta: str, historial=None, cliente=None, permitir_telegram: bool = True) -> dict:
    """Devuelve {"respuesta", "trazas", "vueltas"}. historial: lista de mensajes
    previos {"role": "user"|"assistant", "content": str}."""
    cliente = cliente or _crear_cliente()
    funciones = dict(FUNCIONES)
    texto_usuario = pregunta + " " + " ".join(m.get("content", "") for m in (historial or [])
                                               if m.get("role") == "user")
    funciones["regresion_lineal_simple"] = _solo_valores_del_usuario(
        regresion.regresion_lineal_simple, texto_usuario, "valor_x")
    funciones["regresion_lineal_multiple"] = _solo_valores_del_usuario(
        regresion.regresion_lineal_multiple, texto_usuario, "valores")
    if not permitir_telegram:
        funciones["enviar_telegram"] = lambda **_: {
            "error": "Se alcanzó el límite de envíos a Telegram de esta sesión."}

    mensajes = [{"role": "system", "content": SYSTEM_PROMPT}]
    obligatorias = _herramientas_obligatorias(pregunta)
    if obligatorias:
        mensajes.append({"role": "system", "content": (
            "Para esta pregunta consulta OBLIGATORIAMENTE estas herramientas antes de responder y explica cada "
            "modelo con SUS resultados reales (métricas, coeficientes, reglas o ecuación), no con teoría general "
            "ni ejemplos inventados: " + "; ".join(obligatorias) + ".")})
    mensajes += [m for m in (historial or [])[-6:] if m.get("role") in ("user", "assistant")]
    mensajes.append({"role": "user", "content": pregunta})
    trazas = []

    for vuelta in range(1, MAX_VUELTAS + 1):
        respuesta, error = None, None
        for _intento in range(2):  # un reintento si el modelo arma mal una llamada
            try:
                respuesta = cliente.chat.completions.create(
                    model=config.LLM_MODEL, messages=mensajes, tools=HERRAMIENTAS,
                    tool_choice="auto", temperature=0.2, max_tokens=1500)
                break
            except Exception as e:
                error = e
        if respuesta is None:
            return {"respuesta": f"No se pudo obtener respuesta del modelo "
                                 f"({error.__class__.__name__}: {error}).",
                    "trazas": trazas, "vueltas": vuelta, "error": True}
        msg = respuesta.choices[0].message
        llamadas = msg.tool_calls or []
        if not llamadas:
            return {"respuesta": msg.content or "(El modelo no devolvió texto.)",
                    "trazas": trazas, "vueltas": vuelta}

        mensajes.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": t.id, "type": "function",
             "function": {"name": t.function.name, "arguments": t.function.arguments}}
            for t in llamadas]})
        for t in llamadas:
            resultado = ejecutar_herramienta(t.function.name, t.function.arguments, funciones)
            ok = not (isinstance(resultado, dict) and "error" in resultado)
            trazas.append({"vuelta": vuelta, "herramienta": t.function.name,
                           "argumentos": t.function.arguments, "ok": ok,
                           "resultado": resultado})
            mensajes.append({"role": "tool", "tool_call_id": t.id,
                             "content": json.dumps(resultado, ensure_ascii=False, default=str)})

    return {"respuesta": f"Se alcanzó el límite de {MAX_VUELTAS} pasos sin una respuesta final. "
                         "Intenta con una pregunta más específica.",
            "trazas": trazas, "vueltas": MAX_VUELTAS}
