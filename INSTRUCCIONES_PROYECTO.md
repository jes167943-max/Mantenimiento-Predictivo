# Instrucciones del proyecto: Sistema de Mantenimiento Predictivo con Agente de IA

> **Para el asistente de programación (CMD):** lee este archivo completo antes de escribir código.
> Sigue las tareas en orden, una por una, y espera la confirmación del usuario al terminar cada una.
> No inventes columnas: usa exactamente los nombres de la tabla de la sección 3.

## 1. Qué se construye

Una aplicación web en **Streamlit**, publicada en **Streamlit Community Cloud**, que:

1. Lee los datos de la tabla `mantenimiento_predictivo` en **Supabase**, que es la única fuente de verdad.
2. Muestra un tablero de mantenimiento predictivo: KPIs, Pareto de modos de falla, gráficos y explorador de datos.
3. Tiene un **simulador**: el usuario mueve los controles (rpm, torque, desgaste, temperaturas y tipo) y la app calcula la probabilidad de falla y el modo de falla probable.
4. Tiene un **agente de IA**: Groq con el modelo `openai/gpt-oss-20b` y *tool calling*. El agente responde preguntas en lenguaje natural usando herramientas de Python, genera reportes PDF y los envía por Telegram.

**Principio de diseño:** el modelo de lenguaje interpreta la pregunta y redacta la respuesta, pero **no calcula**. Toda cifra sale de una función de Python que consulta Supabase.

## 2. Herramientas

- Python 3.11, con un entorno virtual `.venv`.
- `streamlit`, `supabase`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `altair`, `matplotlib`, `reportlab`, `groq`, `requests`, `python-dotenv` y `pytest`.
- Las credenciales van en `.env` (en local) y en *Secrets* (en Streamlit Cloud). El `.env` **nunca** se sube a GitHub y debe estar en `.gitignore`.

Variables de `.env`:

```
SUPABASE_URL=
SUPABASE_KEY=            # clave anon/publishable (solo lectura), NO service_role
GROQ_API_KEY=
LLM_MODEL=openai/gpt-oss-20b
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
```

## 3. Datos: tabla `mantenimiento_predictivo` (10 000 filas)

| Columna | Tipo | Significado |
|---|---|---|
| udi | int | Identificador del registro (clave primaria) |
| product_id | text | Código del producto |
| tipo / calidad | text | L = Baja, M = Media, H = Alta |
| temp_aire_k, temp_proceso_k | num | Temperaturas en Kelvin |
| temp_aire_c, temp_proceso_c | num | Las mismas temperaturas en °C (usar estas en la web) |
| delta_temp_k | num | temp_proceso − temp_aire |
| velocidad_rpm | int | Velocidad de rotación |
| torque_nm | num | Torque (Nm) |
| potencia_w | num | torque × rpm × 2π/60 |
| desgaste_min | int | Desgaste de la herramienta (min) |
| sobreesfuerzo | num | desgaste_min × torque_nm |
| falla_maquina | 0/1 | **Variable objetivo** |
| twf, hdf, pwf, osf, rnf | 0/1 | Modos de falla |
| modo_falla | text | SIN_FALLA, HDF, PWF, OSF, TWF, RNF, MULTIPLE o SIN_MODO |
| inconsistencia | text | Vacío, o una nota si la etiqueta del dato original es incoherente |

Datos de control para las pruebas: 10 000 registros y 339 fallas (3,39 %). Por tipo, L tiene 235 fallas, M 83 y H 21. Hay 9 fallas sin modo registrado y 18 casos RNF marcados sin falla.

**Importante:**
- No es una serie de tiempo; no hay fechas.
- No usar twf, hdf, pwf, osf, rnf ni modo_falla como entradas del modelo, porque son parte de la respuesta (fuga de información).
- Las clases están desbalanceadas: no reportar *accuracy*; usar recall, F1 y la matriz de confusión.

**Reglas físicas de los modos de falla** (sirven para el diagnóstico explicable):
- **HDF** (disipación de calor): delta_temp_k < 8,6 **y** velocidad_rpm < 1380.
- **PWF** (potencia): potencia_w < 3500 **o** potencia_w > 9000.
- **OSF** (sobreesfuerzo): sobreesfuerzo > 11 000 (L), 12 000 (M) o 13 000 (H).
- **TWF** (desgaste): riesgo cuando desgaste_min está entre 200 y 240.
- **RNF**: falla aleatoria (0,1 %); no se puede predecir.

## 4. Estructura de carpetas

```
mantenimiento_predictivo/
├── app.py                      # interfaz Streamlit
├── agente.py                   # cliente Groq + catálogo de herramientas + bucle (máx. 6 vueltas)
├── config.py                   # carga .env / st.secrets
├── entrenar_modelo.py          # entrena y guarda modelos/modelo.pkl
├── modelos/modelo.pkl
├── servicios/supabase_client.py
├── herramientas/
│   ├── consultas.py            # KPIs, Pareto, comparaciones (Supabase + pandas)
│   ├── prediccion.py           # predecir_falla, diagnosticar_modo
│   └── reportes.py             # generar_grafico, generar_pdf, enviar_telegram
├── prompts/sistema.py          # reglas del agente (SYSTEM_PROMPT)
├── tests/                      # pytest: cada herramienta contra pandas
├── outputs/reportes/ y outputs/graficos/
├── requirements.txt
├── .gitignore                  # incluye .env, .venv, outputs/
└── .env                        # NO se sube
```

## 5. Herramientas del agente

| Herramienta | Parámetros | Devuelve |
|---|---|---|
| `kpis_generales` | tipo (opcional: L/M/H/todos) | registros, fallas, tasa de falla y promedios de las variables |
| `pareto_modos_falla` | tipo (opcional) | casos por modo de falla, % y % acumulado |
| `comparar_tipos` | — | tasa de falla y promedios por tipo L/M/H |
| `estadisticas_variable` | variable, falla (0/1/todos) | min, max, media y percentiles |
| `predecir_falla` | tipo, temp_aire_c, temp_proceso_c, velocidad_rpm, torque_nm, desgaste_min | probabilidad de falla (modelo) + modos activados por las reglas físicas + nivel de riesgo |
| `generar_grafico` | tipo_grafico | ruta del PNG |
| `generar_pdf` | pregunta | ruta del PDF (con cifras reales de las herramientas) |
| `enviar_telegram` | mensaje, ruta_archivo | confirmación |

## 6. Páginas (pestañas) de la web

1. **Panel ejecutivo:** KPIs (tasa de falla, fallas totales, desgaste y torque promedio), tasa de falla por tipo y comparación de variables entre equipos con falla y sin falla. **Todos los KPIs se calculan** según el filtro; ninguno se escribe fijo en el código.
2. **Análisis de fallas:** Pareto de modos de falla, dispersión torque frente a rpm coloreada por falla y distribución del desgaste.
3. **Simulador / gemelo digital:** controles deslizantes, probabilidad de falla, semáforo (verde < 30 %, ámbar 30–70 %, rojo > 70 %), modos de falla activados con su explicación y un plan de acción. Si el resultado es rojo, ofrece un botón para enviar una alerta por Telegram.
4. **Explorador de datos:** tabla filtrable con exportación a CSV y las métricas del modelo (matriz de confusión, recall y F1).
5. **Consola del agente:** chat, órdenes rápidas y una lista de las herramientas que **realmente** se ejecutaron en cada respuesta.

## 7. Reglas obligatorias (lecciones del proyecto anterior)

1. `agente.py` debe enviar `SYSTEM_PROMPT` como primer mensaje y limitar el bucle a 6 vueltas.
2. Si un parámetro es inválido, la herramienta devuelve un mensaje de error claro; **nunca** lo reemplaza en silencio por un valor por defecto.
3. Registrar cada `tool_call` (nombre y argumentos) y mostrarla en la consola.
4. Cada herramienta debe tener una prueba en `tests/` que compare su resultado con un cálculo de pandas sobre el CSV.
5. El modelo por defecto debe ser el mismo en `config.py` y en `agente.py`.
6. Proteger el envío a Telegram: como máximo 5 envíos por sesión.

## 8. Tareas en orden

- **T01** Crear la carpeta, el entorno virtual, `requirements.txt`, `.gitignore` y `.env` vacío.
- **T02** `servicios/supabase_client.py` + `test_db.py`, que debe imprimir `10000 registros, 339 fallas`.
- **T03** `herramientas/consultas.py` y sus pruebas.
- **T04** `entrenar_modelo.py`: RandomForest con `class_weight="balanced"`, división estratificada 80/20 y entradas tipo (*one-hot*) + las 5 variables + delta_temp_k, potencia_w y sobreesfuerzo. Debe imprimir recall, F1 y la matriz de confusión, y guardar `modelos/modelo.pkl`.
- **T05** `herramientas/prediccion.py`: predecir_falla + diagnosticar_modo (reglas de la sección 3).
- **T06** `herramientas/reportes.py`: gráfico, PDF y Telegram.
- **T07** `prompts/sistema.py` y `agente.py`.
- **T08** `app.py`: las 5 pestañas.
- **T09** Pruebas locales: `pytest -q` y `streamlit run app.py`.
- **T10** Subir a GitHub (sin `.env`) y desplegar en Streamlit Community Cloud, cargando los Secrets.
