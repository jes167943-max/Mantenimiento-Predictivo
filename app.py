"""T08 - Sistema de Mantenimiento Predictivo con Agente de IA (Streamlit).

Ejecutar en local:   streamlit run app.py
"""
import json
import os
import time

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mantenimiento Predictivo con IA", page_icon="🛠️", layout="wide")
alt.data_transformers.disable_max_rows()

import config  # noqa: E402  (lee .env o st.secrets)
from agente import consultar_agente  # noqa: E402
from herramientas import consultas as c  # noqa: E402
from herramientas.prediccion import predecir_falla  # noqa: E402
from herramientas.reportes import enviar_telegram  # noqa: E402
from servicios.supabase_client import leer_tabla  # noqa: E402

LIMITE_TELEGRAM = 5
AZUL, ROJO, GRIS, VERDE, AMBAR = "#2563eb", "#dc2626", "#94a3b8", "#16a34a", "#d97706"

st.markdown("""
<style>
.block-container {padding-top: 3.2rem;}
.insignia {display:inline-block; padding:2px 10px; margin-right:6px; border-radius:12px;
           font-size:0.78rem; background:#e0e7ff; color:#1e3a8a;}
.riesgo {padding:18px; border-radius:12px; color:white; text-align:center;}
.riesgo .nivel {font-size:2.2rem; font-weight:700; line-height:1.3;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- datos
@st.cache_data(ttl=3600, show_spinner="Cargando datos desde Supabase…")
def cargar_datos() -> pd.DataFrame:
    return leer_tabla()


@st.cache_data
def cargar_metricas():
    ruta = os.path.join("modelos", "metricas.json")
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


try:
    df = cargar_datos()
except Exception as e:
    st.error(f"No se pudo conectar con Supabase: {e}")
    st.info("Revise SUPABASE_URL y SUPABASE_KEY en el archivo .env (local) o en Secrets (nube).")
    st.stop()

df["inconsistencia"] = df["inconsistencia"].fillna("")
c.establecer_datos(df)
metricas = cargar_metricas()

for clave, valor in {"mensajes": [], "envios_telegram": 0}.items():
    st.session_state.setdefault(clave, valor)


def puede_enviar_telegram() -> bool:
    return st.session_state.envios_telegram < LIMITE_TELEGRAM


# ----------------------------------------------------------------- cabecera
st.markdown('<span class="insignia">Supabase</span><span class="insignia">Groq · gpt-oss-20b</span>'
            '<span class="insignia">scikit-learn</span><span class="insignia">Telegram</span>',
            unsafe_allow_html=True)
st.title("🛠️ Sistema de Mantenimiento Predictivo con Agente de IA")
st.caption("Conjunto de datos AI4I 2020 · 10 000 registros de operación de una fresadora · "
           "Ingeniería Industrial – UNJFSC")

with st.sidebar:
    st.header("Filtros")
    opcion_tipo = st.radio("Calidad del producto",
                           ["Todos", "L – Baja", "M – Media", "H – Alta"], index=0)
    tipo_sel = "todos" if opcion_tipo == "Todos" else opcion_tipo[0]
    st.divider()
    st.subheader("Modelo predictivo")
    if metricas:
        st.write(f"Random Forest · F1 = **{metricas['f1']:.3f}**")
        st.write(f"Detecta **{metricas['matriz_confusion']['verdaderos_positivos']}** de "
                 f"**{metricas['fallas_en_prueba']}** fallas de prueba")
    else:
        st.warning("Falta modelos/metricas.json. Ejecute: python entrenar_modelo.py")
    st.divider()
    contador_telegram = st.empty()  # se completa al final, después de cualquier envío

tab_panel, tab_fallas, tab_sim, tab_datos, tab_agente = st.tabs(
    ["📊 Panel ejecutivo", "🔍 Análisis de fallas", "🎛️ Simulador", "🗂️ Datos y modelo", "🤖 Agente IA"])

# ----------------------------------------------------------------- 1. Panel ejecutivo
with tab_panel:
    k = c.kpis_generales(tipo_sel)
    col = st.columns(4)
    col[0].metric("Registros analizados", f"{k['registros']:,}")
    col[1].metric("Fallas registradas", f"{k['fallas']:,}")
    col[2].metric("Tasa de falla", f"{k['tasa_falla_pct']:.2f} %")
    col[3].metric("Desgaste promedio", f"{k['promedios']['desgaste_min']:.0f} min")
    st.caption(f"Filtro aplicado: {opcion_tipo}. Todos los indicadores se calculan en vivo con Python.")

    izq, der = st.columns(2)
    with izq:
        st.subheader("Tasa de falla por calidad")
        tipos = pd.DataFrame(c.comparar_tipos())
        tipos["etiqueta"] = tipos["tipo"] + " – " + tipos["calidad"]
        barras = alt.Chart(tipos).mark_bar(color=AZUL).encode(
            x=alt.X("etiqueta:N", title=None, sort=None),
            y=alt.Y("tasa_falla_pct:Q", title="Tasa de falla (%)"),
            tooltip=["calidad", "registros", "fallas", "tasa_falla_pct"])
        texto = barras.mark_text(dy=-8).encode(text=alt.Text("tasa_falla_pct:Q", format=".2f"))
        st.altair_chart((barras + texto).properties(height=320), width="stretch")
    with der:
        st.subheader("¿En qué se diferencian los equipos que fallan?")
        dif = pd.DataFrame(c.comparar_falla_vs_normal())
        st.altair_chart(alt.Chart(dif).mark_bar().encode(
            y=alt.Y("descripcion:N", title=None, sort="-x", axis=alt.Axis(labelLimit=280)),
            x=alt.X("diferencia_pct:Q", title="Diferencia del promedio con falla vs. sin falla (%)"),
            color=alt.condition("datum.diferencia_pct > 0", alt.value(ROJO), alt.value(AZUL)),
            tooltip=["descripcion", "sin_falla", "con_falla", "diferencia_pct"],
        ).properties(height=320), width="stretch")
    st.info("Los equipos que fallan operan, en promedio, con **más torque, más desgaste y más "
            "sobreesfuerzo**. Es una asociación observada en los datos, no una prueba de causalidad.")

# ----------------------------------------------------------------- 2. Análisis de fallas
with tab_fallas:
    st.subheader(f"Pareto de modos de falla ({opcion_tipo})")
    pareto = pd.DataFrame(c.pareto_modos_falla(tipo_sel))
    base = alt.Chart(pareto).encode(x=alt.X("modo:N", sort=None, title="Modo de falla",
                                            axis=alt.Axis(labelAngle=0)))
    barras = base.mark_bar(color=AZUL).encode(
        y=alt.Y("casos:Q", title="Casos"), tooltip=["descripcion", "casos", "porcentaje", "acumulado"])
    linea = base.mark_line(color=ROJO, point=True).encode(
        y=alt.Y("acumulado:Q", title="% acumulado", scale=alt.Scale(domain=[0, 100])))
    regla80 = alt.Chart(pd.DataFrame({"y": [80]})).mark_rule(strokeDash=[4, 4], color=GRIS).encode(
        y=alt.Y("y:Q", title="% acumulado", scale=alt.Scale(domain=[0, 100])))
    st.altair_chart(alt.layer(barras, linea + regla80).resolve_scale(y="independent")
                    .properties(height=340), width="stretch")
    if len(pareto) >= 3:
        st.caption(f"Los tres primeros modos ({', '.join(pareto['modo'][:3])}) explican el "
                   f"{pareto['acumulado'].iloc[2]:.1f} % de los casos de falla.")

    izq, der = st.columns(2)
    datos_tipo = df if tipo_sel == "todos" else df[df["tipo"] == tipo_sel]
    with izq:
        st.subheader("Torque vs. velocidad")
        graf = datos_tipo.assign(estado=datos_tipo["falla_maquina"].map({0: "Sin falla", 1: "Con falla"}))
        st.altair_chart(alt.Chart(graf).mark_circle(opacity=0.5).encode(
            x=alt.X("velocidad_rpm:Q", title="Velocidad (rpm)", scale=alt.Scale(zero=False)),
            y=alt.Y("torque_nm:Q", title="Torque (Nm)"),
            color=alt.Color("estado:N", scale=alt.Scale(domain=["Sin falla", "Con falla"],
                                                        range=[GRIS, ROJO]), title=None),
            size=alt.condition("datum.estado == 'Con falla'", alt.value(40), alt.value(8)),
            tooltip=["udi", "tipo", "velocidad_rpm", "torque_nm", "desgaste_min", "modo_falla"],
        ).properties(height=360), width="stretch")
        st.caption("Las fallas se concentran en los extremos: baja velocidad con alto torque "
                   "(sobrecarga) y alta velocidad con bajo torque (potencia insuficiente).")
    with der:
        st.subheader("Desgaste de la herramienta")
        st.altair_chart(alt.Chart(graf).mark_bar(opacity=0.75).encode(
            x=alt.X("desgaste_min:Q", bin=alt.Bin(step=20), title="Desgaste (min)"),
            y=alt.Y("count():Q", stack=None, title="Registros"),
            color=alt.Color("estado:N", scale=alt.Scale(domain=["Sin falla", "Con falla"],
                                                        range=[GRIS, ROJO]), title=None),
        ).properties(height=360), width="stretch")
        st.caption("Por encima de 200 min de uso aumentan las fallas por desgaste (TWF).")

# ----------------------------------------------------------------- 3. Simulador
with tab_sim:
    st.subheader("Simulador de condiciones de operación (gemelo digital)")
    st.caption("Mueva los controles: el modelo calcula la probabilidad de falla y las reglas "
               "físicas explican qué modo de falla se activaría.")
    entrada, salida = st.columns([1, 1.25])
    with entrada:
        tipo_sim = st.selectbox("Calidad del producto", ["L", "M", "H"],
                                format_func=lambda t: {"L": "L – Baja", "M": "M – Media", "H": "H – Alta"}[t])
        t_aire = st.slider("Temperatura del aire (°C)", 20.0, 35.0, 26.9, 0.1)
        t_proc = st.slider("Temperatura del proceso (°C)", 30.0, 45.0, 36.9, 0.1)
        rpm = st.slider("Velocidad de rotación (rpm)", 1100, 3000, 1500, 10)
        torque = st.slider("Torque (Nm)", 3.0, 80.0, 40.0, 0.5)
        desgaste = st.slider("Desgaste de la herramienta (min)", 0, 260, 100, 1)

    r = predecir_falla(tipo_sim, t_aire, t_proc, rpm, torque, desgaste)
    with salida:
        if "error" in r:
            st.error(r["error"])
        else:
            color = {"BAJO": VERDE, "MEDIO": AMBAR, "ALTO": ROJO}[r["nivel_riesgo"]]
            st.markdown(f'<div class="riesgo" style="background:{color}">'
                        f'<div>Riesgo de falla</div><div class="nivel">{r["nivel_riesgo"]}</div>'
                        f'<div>Probabilidad según el modelo: {r["probabilidad_falla_pct"]:.1f} %</div></div>',
                        unsafe_allow_html=True)
            d = r["variables_derivadas"]
            m = st.columns(3)
            m[0].metric("Diferencia de temperatura", f"{d['delta_temp_k']:.1f} K")
            m[1].metric("Potencia", f"{d['potencia_w']:,.0f} W")
            m[2].metric("Sobreesfuerzo", f"{d['sobreesfuerzo']:,.0f}",
                        help=f"Límite para tipo {tipo_sim}: {d['limite_sobreesfuerzo']:,}")
            st.markdown("**Diagnóstico por modo de falla**")
            for modo in r["diagnostico"]:
                icono = "🔴" if modo["activo"] else "🟢"
                st.markdown(f"{icono} **{modo['modo']} – {modo['nombre']}**: {modo['explicacion']}")
            st.markdown("**Plan de acción**")
            for accion in r["acciones"]:
                st.markdown(f"- {accion}")
            for adv in r["advertencias"]:
                st.warning(adv)
            if r["nivel_riesgo"] == "ALTO":
                if st.button("📲 Enviar alerta a Telegram", disabled=not puede_enviar_telegram()):
                    texto = (f"⚠️ ALERTA DE MANTENIMIENTO – Riesgo ALTO\n"
                             f"Tipo {tipo_sim} | Aire {t_aire} °C | Proceso {t_proc} °C | {rpm} rpm | "
                             f"{torque} Nm | Desgaste {desgaste} min\n"
                             f"Probabilidad: {r['probabilidad_falla_pct']:.1f} % | "
                             f"Modos activados: {', '.join(r['modos_activados']) or 'ninguno'}\n"
                             f"Acción: {r['acciones'][0]}")
                    envio = enviar_telegram(texto)
                    if envio.get("enviado"):
                        st.session_state.envios_telegram += 1
                        st.success("Alerta enviada a Telegram.")
                    else:
                        st.error(envio.get("error", "No se pudo enviar."))

# ----------------------------------------------------------------- 4. Datos y modelo
with tab_datos:
    st.subheader("Explorador de datos")
    f1, f2, f3 = st.columns(3)
    sel_tipo = f1.multiselect("Tipo", ["L", "M", "H"], default=["L", "M", "H"])
    sel_falla = f2.selectbox("Estado", ["Todos", "Solo con falla", "Solo sin falla"])
    sel_modo = f3.multiselect("Modo de falla", sorted(df["modo_falla"].unique()),
                              placeholder="Elegir uno o varios modos")
    vista = df[df["tipo"].isin(sel_tipo)]
    if sel_falla == "Solo con falla":
        vista = vista[vista["falla_maquina"] == 1]
    elif sel_falla == "Solo sin falla":
        vista = vista[vista["falla_maquina"] == 0]
    if sel_modo:
        vista = vista[vista["modo_falla"].isin(sel_modo)]
    columnas = ["udi", "product_id", "tipo", "temp_aire_c", "temp_proceso_c", "velocidad_rpm",
                "torque_nm", "desgaste_min", "potencia_w", "sobreesfuerzo", "falla_maquina",
                "modo_falla", "inconsistencia"]
    st.caption(f"{len(vista):,} registros seleccionados")
    st.dataframe(vista[columnas], width="stretch", height=360, hide_index=True)
    st.download_button("⬇️ Descargar selección en CSV", vista[columnas].to_csv(index=False).encode("utf-8"),
                       "mantenimiento_seleccion.csv", "text/csv")
    n_inc = int((df["inconsistencia"].fillna("") != "").sum())
    st.caption(f"Calidad de datos: {n_inc} registros tienen etiquetas incoherentes en el dataset "
               "original (columna 'inconsistencia'); se conservaron sin modificar.")

    st.divider()
    st.subheader("Desempeño del modelo predictivo")
    if metricas:
        m = st.columns(4)
        m[0].metric("Recall", f"{metricas['recall']:.3f}", help="Fallas detectadas / fallas reales")
        m[1].metric("Precisión", f"{metricas['precision']:.3f}", help="Alertas correctas / alertas emitidas")
        m[2].metric("F1", f"{metricas['f1']:.3f}")
        m[3].metric("ROC AUC", f"{metricas['roc_auc']:.3f}")
        izq, der = st.columns(2)
        with izq:
            mc = metricas["matriz_confusion"]
            st.markdown("**Matriz de confusión** (20 % de prueba, "
                        f"{metricas['registros_prueba']:,} registros)")
            st.table(pd.DataFrame(
                {"Predicho: sin falla": [mc["verdaderos_negativos"], mc["falsos_negativos"]],
                 "Predicho: falla": [mc["falsos_positivos"], mc["verdaderos_positivos"]]},
                index=["Real: sin falla", "Real: falla"]))
            st.caption("No se usa la exactitud (accuracy): con 3,39 % de fallas, un modelo que "
                       "nunca predice falla tendría 96,6 % de exactitud y no serviría.")
        with der:
            imp = pd.DataFrame(list(metricas["importancia_variables"].items()),
                               columns=["variable", "importancia"])
            st.markdown("**Importancia de las variables**")
            st.altair_chart(alt.Chart(imp).mark_bar(color=AZUL).encode(
                y=alt.Y("variable:N", sort="-x", title=None), x=alt.X("importancia:Q", title="Importancia"),
            ).properties(height=300), width="stretch")
        st.caption(f"{metricas['modelo']} · entrenado el {metricas['fecha_entrenamiento']} · "
                   f"F1 en validación cruzada: {metricas['f1_validacion_cruzada_media']:.3f} "
                   f"± {metricas['f1_validacion_cruzada_desv']:.3f}")

# ----------------------------------------------------------------- 5. Agente IA
with tab_agente:
    st.subheader("🤖 Consola del agente de IA")
    st.caption("El modelo de lenguaje interpreta la pregunta y elige herramientas; todas las cifras "
               "las calcula Python. Debajo de cada respuesta se muestran las herramientas ejecutadas.")

    rapidas = {
        "📊 Tasa de falla por tipo": "¿Cuál es la tasa de falla por tipo de producto?",
        "📉 Pareto de fallas": "Muéstrame el Pareto de los modos de falla y explica qué modos priorizar.",
        "🎯 Predecir un caso": "Una máquina tipo L opera con aire a 30 °C, proceso a 37 °C, 1300 rpm, "
                              "torque de 50 Nm y desgaste de 100 min. ¿Fallará?",
        "📄 PDF a Telegram": "Genera el gráfico de Pareto, luego el reporte PDF y envíalo a mi Telegram.",
    }
    pregunta = None
    botones = st.columns(len(rapidas) + 1)
    for i, (etiqueta, texto) in enumerate(rapidas.items()):
        if botones[i].button(etiqueta):
            ultima = st.session_state.get("ultima_rapida", ("", 0.0))
            if ultima[0] == texto and time.time() - ultima[1] < 30:
                st.toast("Esa orden ya se está procesando; espere la respuesta.")
            else:
                st.session_state.ultima_rapida = (texto, time.time())
                pregunta = texto
    if botones[-1].button("🗑️ Limpiar"):
        st.session_state.mensajes = []
        st.rerun()

    for msg in st.session_state.mensajes:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trazas"):
                with st.expander(f"🔧 Herramientas ejecutadas ({len(msg['trazas'])})"):
                    for t in msg["trazas"]:
                        st.markdown(f"{'✅' if t['ok'] else '❌'} `{t['herramienta']}` "
                                    f"(paso {t['vuelta']}) · argumentos: `{t['argumentos']}`")
                        if not t["ok"]:
                            st.caption(f"Error devuelto: {t['resultado'].get('error')}")

    escrita = st.chat_input("Escriba su pregunta sobre fallas, riesgos o reportes…")
    pregunta = escrita or pregunta

    if pregunta:
        historial = [{"role": m["role"], "content": m["content"]} for m in st.session_state.mensajes]
        st.session_state.mensajes.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)
        with st.chat_message("assistant"):
            with st.status("El agente está trabajando…", expanded=False) as estado:
                try:
                    r = consultar_agente(pregunta, historial=historial,
                                         permitir_telegram=puede_enviar_telegram())
                except Exception as e:
                    r = {"respuesta": f"Ocurrió un problema: {e}. Intente reformular la pregunta.",
                         "trazas": []}
                for t in r["trazas"]:
                    estado.write(f"{'✅' if t['ok'] else '❌'} {t['herramienta']}")
                estado.update(label=f"Listo · {len(r['trazas'])} herramienta(s) ejecutada(s)",
                              state="complete")
            st.markdown(r["respuesta"])
        enviados = sum(1 for t in r["trazas"] if t["herramienta"] == "enviar_telegram" and t["ok"])
        st.session_state.envios_telegram += enviados
        st.session_state.mensajes.append(
            {"role": "assistant", "content": r["respuesta"], "trazas": r["trazas"]})
        st.rerun()

    # Archivos generados en ESTA sesión (se toman de las trazas, no de otros usuarios)
    rutas = {"generar_pdf": None, "generar_grafico": None}
    for msg in st.session_state.mensajes:
        for t in msg.get("trazas") or []:
            if t["ok"] and t["herramienta"] in rutas and isinstance(t["resultado"], dict):
                rutas[t["herramienta"]] = t["resultado"].get("ruta")
    if rutas["generar_pdf"] and os.path.exists(rutas["generar_pdf"]):
        with open(rutas["generar_pdf"], "rb") as f:
            st.download_button("⬇️ Descargar el último reporte PDF", f.read(),
                               os.path.basename(rutas["generar_pdf"]), "application/pdf")
    if rutas["generar_grafico"] and os.path.exists(rutas["generar_grafico"]):
        with st.expander("🖼️ Ver el último gráfico generado"):
            st.image(rutas["generar_grafico"])

contador_telegram.caption(
    f"Envíos a Telegram en esta sesión: {st.session_state.envios_telegram} / {LIMITE_TELEGRAM}")
