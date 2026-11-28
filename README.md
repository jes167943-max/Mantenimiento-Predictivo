# Sistema de Mantenimiento Predictivo con Agente de IA

Aplicación web de soporte a la decisión para el mantenimiento predictivo de una fresadora,
construida sobre el conjunto de datos **AI4I 2020** (10 000 registros, 339 fallas).

**Aplicación publicada:** https://mantenimiento-predictivo-unjfsc.streamlit.app

Universidad Nacional José Faustino Sánchez Carrión – Ingeniería Industrial.

## Qué hace

| Módulo | Función |
|---|---|
| Panel ejecutivo | KPIs filtrables por calidad del producto (L/M/H) y comparación de equipos con y sin falla |
| Análisis de fallas | Pareto de modos de falla (HDF, OSF, PWF, TWF, RNF), torque vs. velocidad, desgaste |
| Simulador | Probabilidad de falla (Random Forest) + diagnóstico por reglas físicas + alerta a Telegram |
| Datos y modelo | Explorador con exportación a CSV, matriz de confusión e importancia de variables |
| Agente IA | Chat en lenguaje natural (Groq · `openai/gpt-oss-20b`) con 9 herramientas, traza de ejecución, reporte PDF y envío a Telegram |

**Principio de diseño:** el modelo de lenguaje interpreta y redacta; **Python consulta y calcula**.
Toda cifra proviene de una herramienta, y el reporte PDF no admite texto libre del modelo.

## Arquitectura

```
Supabase (tabla mantenimiento_predictivo)  ←  servicios/supabase_client.py
        │
        ├── herramientas/consultas.py   KPIs, Pareto, comparaciones (pandas)
        ├── herramientas/prediccion.py  Random Forest + reglas físicas de falla
        └── herramientas/reportes.py    gráficos (Matplotlib), PDF (ReportLab), Telegram
                 │
agente.py (Groq + tool calling, máx. 6 pasos, traza real)  ←  prompts/sistema.py
                 │
app.py (Streamlit, 5 pestañas)
```

## Resultados del modelo (20 % de prueba, 2 000 registros)

| Recall | Precisión | F1 | ROC AUC | Fallas detectadas |
|---|---|---|---|---|
| 0.838 | 0.838 | 0.838 | 0.982 | 57 de 68 |

## Ejecución local (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python test_db.py            # verifica la conexión: 10000 registros, 339 fallas
python entrenar_modelo.py    # entrena y guarda modelos/modelo.pkl
pytest -q                    # 30 pruebas automáticas
streamlit run app.py
```

Variables requeridas en `.env` (local) o en *Secrets* (Streamlit Cloud):
`SUPABASE_URL`, `SUPABASE_KEY` (clave publishable, solo lectura), `GROQ_API_KEY`, `LLM_MODEL`,
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`. El archivo `.env` nunca se sube al repositorio.

## Fuente de datos

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Conjunto de datos].
UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
