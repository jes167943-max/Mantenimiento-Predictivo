"""T08 - Sistema de Mantenimiento Predictivo con Agente de IA (Streamlit).

Ejecutar en local:   streamlit run app.py
"""
import json
import os
import re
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
from herramientas import regresion as rg  # noqa: E402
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


def md_agente(texto: str) -> str:
    """Convierte fórmulas LaTeX del modelo (\\[ \\] y \\( \\)) al formato de Streamlit ($$ y $)."""
    texto = re.sub(r"\\\[(.+?)\\\]", lambda m: "$$" + m.group(1).strip() + "$$", texto or "", flags=re.S)
    return re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m.group(1).strip() + "$", texto, flags=re.S)


# ----------------------------------------------------------------- datos
@st.cache_data(ttl=3600, show_spinner="Cargando datos desde Supabase…")
def cargar_datos() -> pd.DataFrame:
    return leer_tabla()


RUTA_METRICAS = os.path.join("modelos", "metricas.json")


@st.cache_data
def _leer_metricas(fecha_archivo: float):
    """La fecha de modificación del archivo forma parte de la clave de la caché: si se suben
    métricas nuevas (git push), la caché se renueva sola, sin reiniciar la app."""
    with open(RUTA_METRICAS, encoding="utf-8") as f:
        return json.load(f)


def cargar_metricas():
    if not os.path.exists(RUTA_METRICAS):
        return None
    return _leer_metricas(os.path.getmtime(RUTA_METRICAS))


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
        st.write(f"Principal: Random Forest · F1 = **{metricas['f1']:.3f}**")
        if "comparacion_modelos" in metricas:
            st.caption("Clasificación comparada con regresión logística y árbol de decisión "
                       "(pestaña Datos y modelo). Regresión lineal en su propia pestaña.")
        st.write(f"Detecta **{metricas['matriz_confusion']['verdaderos_positivos']}** de "
                 f"**{metricas['fallas_en_prueba']}** fallas de prueba")
    else:
        st.warning("Falta modelos/metricas.json. Ejecute: python entrenar_modelo.py")
    st.divider()
    contador_telegram = st.empty()  # se completa al final, después de cualquier envío

tab_panel, tab_fallas, tab_sim, tab_reg, tab_datos, tab_agente = st.tabs(
    ["📊 Panel ejecutivo", "🔍 Análisis de fallas", "🎛️ Simulador", "📈 Regresión lineal",
     "🗂️ Datos y modelo", "🤖 Agente IA"])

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
            x=alt.X("etiqueta:N", title=None, sort=None, axis=alt.Axis(labelAngle=0, labelFontSize=12)),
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
            if r.get("probabilidad_por_modelo_pct"):
                st.markdown("**Probabilidad de falla según cada modelo**")
                cols = st.columns(len(r["probabilidad_por_modelo_pct"]))
                for col, (nombre, valor) in zip(cols, r["probabilidad_por_modelo_pct"].items()):
                    col.metric(nombre, f"{valor:.1f} %")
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
@st.cache_data(show_spinner="Entrenando modelos de regresión…")
def comparar_regresiones_cache(y, x_simple, x_mult):
    return rg.comparar_regresiones(y, x_simple, list(x_mult), df=cargar_datos())


with tab_reg:
    st.subheader("Regresión lineal: predecir un valor numérico")
    st.caption("La regresión lineal estima un número (por ejemplo, el torque) a partir de otras variables. "
               "Se entrena con el 80 % de los datos y se valida con el 20 % restante usando MAE, RMSE y R².")
    nombres_reg = {k: f"{d} ({u})" for k, (d, u) in rg.VARIABLES_REGRESION.items()}
    c1, c2, c3 = st.columns([1, 1, 1.4])
    y_reg = c1.selectbox("Variable a predecir (y)", list(nombres_reg), format_func=nombres_reg.get,
                         index=list(nombres_reg).index(rg.Y_POR_DEFECTO))
    opciones_x = [v for v in nombres_reg if v != y_reg]
    x_simple = c2.selectbox("X de la regresión simple", opciones_x, format_func=nombres_reg.get,
                            index=opciones_x.index(rg.X_SIMPLE_POR_DEFECTO)
                            if rg.X_SIMPLE_POR_DEFECTO in opciones_x else 0)
    defecto_mult = [v for v in rg.X_MULTIPLE_POR_DEFECTO if v in opciones_x and v != x_simple]
    extra = c3.multiselect("Variables que se agregan en la múltiple", [v for v in opciones_x if v != x_simple],
                           default=defecto_mult, format_func=nombres_reg.get)
    x_mult = [x_simple] + extra
    if not extra:
        st.warning("Agregue al menos una variable para la regresión múltiple.")
    else:
        comp_reg = comparar_regresiones_cache(y_reg, x_simple, tuple(x_mult))
        _, simple = rg.ajustar(y_reg, [x_simple], df)
        _, multiple = rg.ajustar(y_reg, x_mult, df)
        def _num(v):
            return "—" if v is None else f"{0.0 if abs(v) < 0.0005 else v:.3f}"
        tabla = pd.DataFrame([{"Modelo": f["modelo"], "N.º de X": len(f["variables_x"]),
                               "MAE": _num(f["mae"]), "RMSE": _num(f["rmse"]), "R²": _num(f["r2"]),
                               "R² ajustado": _num(f["r2_ajustado"])}
                              for f in comp_reg["comparacion"]])
        st.dataframe(tabla, hide_index=True, width="stretch")
        st.caption(f"Simple: {nombres_reg[x_simple]}. Múltiple, árbol de regresión y Random Forest regresor: "
                   f"{', '.join(nombres_reg[v] for v in x_mult)}. MAE y RMSE en {nombres_reg[y_reg]}. "
                   "El árbol y el Random Forest también hacen regresión: sirven de comparación no lineal.")
        st.info(comp_reg["conclusion"])
        for aviso in simple["advertencias"] + multiple["advertencias"]:
            st.warning(aviso)

        izq, der = st.columns(2)
        with izq:
            st.markdown(f"**Regresión lineal simple** · `{simple['ecuacion']}`")
            st.caption(simple["coeficientes"][0]["interpretacion"] + " " + simple["interpretacion_r2"]
                       + f" R² en entrenamiento: {simple['r2_entrenamiento']:.3f}. " + simple["diagnostico_ajuste"])
            muestra = df[[x_simple, y_reg]].astype(float).dropna().sample(1500, random_state=1)
            puntos = alt.Chart(muestra).mark_circle(size=12, opacity=0.35, color=GRIS).encode(
                x=alt.X(f"{x_simple}:Q", title=nombres_reg[x_simple], scale=alt.Scale(zero=False)),
                y=alt.Y(f"{y_reg}:Q", title=nombres_reg[y_reg], scale=alt.Scale(zero=False)))
            recta = alt.Chart(muestra).transform_regression(x_simple, y_reg).mark_line(
                color=ROJO, size=3).encode(x=f"{x_simple}:Q", y=f"{y_reg}:Q")
            st.altair_chart((puntos + recta).properties(height=320), width="stretch")
        with der:
            st.markdown("**Diagnóstico de residuos (regresión simple, datos de prueba)**")
            from sklearn.model_selection import train_test_split
            datos_r = df[[x_simple, y_reg]].astype(float).dropna()
            _, te = train_test_split(datos_r, test_size=0.2, random_state=rg.SEMILLA)
            mod_s, _ = rg.ajustar(y_reg, [x_simple], df)
            res = pd.DataFrame({"Predicho": mod_s.predict(te[[x_simple]])})
            res["Residuo"] = te[y_reg].to_numpy() - res["Predicho"]
            st.altair_chart((alt.Chart(res).mark_circle(size=12, opacity=0.35, color=AZUL).encode(
                x=alt.X("Predicho:Q", title=f"Predicho: {nombres_reg[y_reg]}", scale=alt.Scale(zero=False)),
                y=alt.Y("Residuo:Q", title="Residuo (real − predicho)"))
                + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="black").encode(y="y:Q"))
                .properties(height=320), width="stretch")
            st.caption(simple["residuos"]["interpretacion"] + " Ideal: nube centrada en cero y sin forma.")

        st.markdown(f"**Regresión lineal múltiple** · `{multiple['ecuacion']}`")
        u_y = rg.VARIABLES_REGRESION[y_reg][1]
        coef_m = pd.DataFrame([{"Variable": nombres_reg[c["variable"]], "Coeficiente": c["coeficiente"],
                                "Efecto promedio": f"{c['coeficiente']:+.4g} {u_y} por cada 1 "
                                                   f"{rg.VARIABLES_REGRESION[c['variable']][1]} más",
                                "VIF": multiple["vif"].get(c["variable"])}
                               for c in multiple["coeficientes"]])
        st.dataframe(coef_m, hide_index=True, width="stretch",
                     column_config={"Coeficiente": st.column_config.NumberColumn(format="%.5f"),
                                    "VIF": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Cada efecto supone que las demás variables se mantienen constantes. VIF (factor de inflación "
                   "de la varianza): mayor que 5 indica multicolinealidad entre las X. Los coeficientes son "
                   "asociación, no causalidad.")

        with st.expander("🔢 Predecir con la regresión múltiple"):
            cols = st.columns(len(x_mult))
            valores = {}
            for col, v in zip(cols, x_mult):
                serie = df[v].astype(float)
                valores[v] = col.number_input(nombres_reg[v], value=float(round(serie.median(), 2)),
                                              key=f"reg_{v}")
            mod_m, res_m = rg.ajustar(y_reg, x_mult, df)
            pred = rg._predecir(mod_m, res_m, valores)
            st.metric(f"{nombres_reg[y_reg]} estimado", f"{pred['prediccion']:,.2f} {pred['unidad']}")
            if pred.get("advertencia"):
                st.warning(pred["advertencia"])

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

    NOMBRE_VAR = {"temp_aire_k": "Temperatura del aire (K)", "temp_proceso_k": "Temperatura del proceso (K)",
                  "velocidad_rpm": "Velocidad (rpm)", "torque_nm": "Torque (Nm)", "desgaste_min": "Desgaste (min)",
                  "delta_temp_k": "Diferencia de temperatura (K)", "potencia_w": "Potencia (W)",
                  "sobreesfuerzo": "Sobreesfuerzo", "tipo_L": "Calidad L", "tipo_M": "Calidad M",
                  "tipo_H": "Calidad H"}
    FORMATO_3 = {c: st.column_config.NumberColumn(c, format="%.3f")
                 for c in ("Recall", "Precisión", "F1", "ROC AUC", "PR AUC", "Especificidad",
                           "Importancia")}
    st.divider()
    st.subheader("Clasificación: ¿fallará la máquina? Comparación de modelos")
    if metricas and "comparacion_modelos" in metricas:
        comp = pd.DataFrame([{"Modelo": n, "Recall": r["recall"], "Precisión": r["precision"], "F1": r["f1"],
                              "Especificidad": r.get("especificidad"), "ROC AUC": r["roc_auc"],
                              "PR AUC": r.get("pr_auc"),
                              "Fallas detectadas": f"{r['matriz_confusion']['verdaderos_positivos']} de {r['fallas_en_prueba']}",
                              "Falsas alarmas": r["matriz_confusion"]["falsos_positivos"]}
                             for n, r in metricas["comparacion_modelos"].items()])
        st.caption("Mismo 80 % de entrenamiento y mismo 20 % de prueba para todos, con umbral 0,5. La "
                   "referencia siempre predice «sin falla»: es el punto de partida que todo modelo debe superar.")
        st.dataframe(comp, hide_index=True, width="stretch", column_config=FORMATO_3)
        izq, der = st.columns([1, 1])
        with izq:
            mejor = comp.loc[comp["F1"].idxmax(), "Modelo"]
            st.altair_chart(alt.Chart(comp).mark_bar().encode(
                y=alt.Y("Modelo:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
                x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1]), title="F1 en prueba"),
                color=alt.condition(f"datum.Modelo == '{mejor}'", alt.value(AZUL), alt.value(GRIS)),
                tooltip=["Modelo", "F1", "Recall", "Precisión", "PR AUC"]).properties(height=200),
                width="stretch")
        with der:
            st.info("La regresión logística traza una frontera lineal, pero las fallas siguen reglas de umbral y "
                    "de ventana (por ejemplo, potencia fuera de 3 500 a 9 000 W). Por eso el árbol y el Random "
                    "Forest las detectan mucho mejor. La regresión lineal no se usa aquí: predice valores "
                    "numéricos (pestaña Regresión lineal).")
        filas_aj = [(n, r["ajuste"]) for n, r in metricas["comparacion_modelos"].items() if r.get("ajuste")]
        if filas_aj:
            with st.expander("🔍 Sobreajuste y estabilidad: entrenamiento vs. validación cruzada"):
                if metricas.get("arbol", {}).get("contraste_sin_limite"):
                    filas_aj.append(("Árbol sin límite (contraste)", metricas["arbol"]["contraste_sin_limite"]))
                aj = pd.DataFrame([{"Modelo": n, "F1 entrenamiento": a["f1_entrenamiento"],
                                    "F1 validación cruzada": a["f1_validacion_cruzada_media"],
                                    "Desv. entre particiones": a["f1_validacion_cruzada_desv"],
                                    "F1 prueba": a.get("f1_prueba"), "Diagnóstico": a["diagnostico"].split(":")[0]}
                                   for n, a in filas_aj])
                st.dataframe(aj, hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                            ("F1 entrenamiento", "F1 validación cruzada", "Desv. entre particiones",
                                             "F1 prueba")})
                st.caption("Sobreajuste: mucho mejor en entrenamiento que en validación (memoriza ruido). Subajuste: "
                           "bajo en ambos (modelo demasiado simple). La desviación entre las 5 particiones mide la "
                           "estabilidad. El árbol sin límite llega a F1 = 1 en entrenamiento pero cae en validación; el "
                           "árbol elegido por validación cruzada lo corrige. Random Forest memoriza el entrenamiento, "
                           "pero su validación y su prueba coinciden: generaliza de forma estable.")
        if os.path.exists(os.path.join("modelos", "arbol.png")):
            with st.expander("🌳 Ver las primeras reglas del árbol de decisión"):
                st.image(os.path.join("modelos", "arbol.png"))
                if metricas.get("arbol"):
                    a = metricas["arbol"]
                    p_ = a["parametros"]
                    st.caption(f"Hiperparámetros elegidos por validación cruzada (GridSearchCV, "
                               f"{a.get('combinaciones_probadas', '—')} combinaciones): profundidad máxima "
                               f"{p_['profundidad_maxima']}, mínimo por hoja {p_['minimo_por_hoja']}, mínimo para "
                               f"dividir {p_.get('minimo_para_dividir', '—')}, poda ccp_alpha "
                               f"{p_.get('poda_ccp_alpha', '—')} · {a['hojas']} hojas, profundidad {a['profundidad']}.")
                st.caption("El árbol encontró por sí solo los límites físicos del conjunto de datos: sobreesfuerzo "
                           "cercano a 11 000 (tipo L) y potencia cercana a 3 500 y 9 000 W.")
        if metricas.get("coeficientes_logistica"):
            with st.expander("📐 Ver los coeficientes de la regresión logística (variables estandarizadas)"):
                coef = pd.DataFrame([{"Variable": NOMBRE_VAR.get(v, v), "Coeficiente": d["coeficiente"],
                                      "Odds ratio": d["odds_ratio"]}
                                     for v, d in metricas["coeficientes_logistica"].items()])
                st.dataframe(coef, hide_index=True, width="stretch",
                             column_config={"Coeficiente": st.column_config.NumberColumn(format="%.3f"),
                                            "Odds ratio": st.column_config.NumberColumn(format="%.3f")},
                             height=35 * (len(coef) + 1) + 3)
                st.caption("p(falla) = 1 / (1 + e^(−z)). Coeficiente positivo: sube la probabilidad de falla; "
                           "negativo: la baja. Odds ratio = e^coeficiente (por cada desviación estándar). Torque, "
                           "velocidad y potencia están relacionadas entre sí, así que se leen con cautela.")
        reales = {n: r for n, r in metricas["comparacion_modelos"].items() if r.get("curva_roc")}
        if reales:
            st.markdown("**Curvas ROC y Precisión–Recall (20 % de prueba)**")
            roc = pd.DataFrame([{"Modelo": n, **p} for n, r in reales.items() for p in r["curva_roc"]])
            # La referencia (probabilidad constante) no tiene curva PR: se dibuja su nivel, la prevalencia.
            pr = pd.DataFrame([{"Modelo": n, **p} for n, r in reales.items() if not n.startswith("Referencia")
                               for p in r["curva_pr"]])
            prevalencia = next((r["pr_auc"] for n, r in reales.items() if n.startswith("Referencia")), None)
            paleta = ["#94a3b8", ROJO, VERDE, AZUL][:len(reales)]
            colores = alt.Scale(domain=list(reales), range=paleta)
            st.markdown(" &nbsp;&nbsp; ".join(
                f"<span style='color:{c_};font-size:1.2em'>■</span> {n}" for n, c_ in zip(reales, paleta)),
                unsafe_allow_html=True)
            izq, der = st.columns(2)
            with izq:
                diag = alt.Chart(pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})).mark_line(
                    strokeDash=[4, 4], color="#64748b").encode(x="fpr:Q", y="tpr:Q")
                st.markdown("**Curva ROC**")
                st.altair_chart((alt.Chart(roc).mark_line(strokeWidth=2.5).encode(
                    x=alt.X("fpr:Q", title="Tasa de falsas alarmas (1 − especificidad)"),
                    y=alt.Y("tpr:Q", title="Recall (fallas detectadas)", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Modelo:N", scale=colores, legend=None))
                    + diag).properties(height=340), width="stretch")
            with der:
                st.markdown("**Curva Precisión–Recall**")
                curvas_pr = alt.Chart(pr).mark_line(strokeWidth=2.5).encode(
                    x=alt.X("recall:Q", title="Recall"),
                    y=alt.Y("precision:Q", title="Precisión", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Modelo:N", scale=colores, legend=None))
                if prevalencia is not None:
                    curvas_pr = curvas_pr + alt.Chart(pd.DataFrame({"y": [prevalencia]})).mark_rule(
                        strokeDash=[4, 4], color="#64748b", strokeWidth=2).encode(y="y:Q")
                st.altair_chart(curvas_pr.properties(height=340), width="stretch")
            st.caption("ROC AUC = 0,5 equivale al azar (línea punteada) y ≈ 1 es excelente. Con fallas escasas "
                       "(3,39 %) la curva Precisión–Recall es más exigente: la referencia queda en la línea punteada "
                       "horizontal (precisión 0,034 = proporción de fallas).")

            con_umbral = [n for n, r in reales.items() if r.get("curva_umbral_validacion")]
            elegido = st.selectbox("Umbral de decisión: ¿qué modelo ver?", con_umbral,
                                   index=len(con_umbral) - 1)
            r_sel = reales[elegido]
            cu = pd.DataFrame(r_sel["curva_umbral_validacion"]).melt("umbral", var_name="Métrica",
                                                                       value_name="Valor")
            cu["Métrica"] = cu["Métrica"].map({"precision": "Precisión", "recall": "Recall", "f1": "F1"})
            regla = alt.Chart(pd.DataFrame({"u": [0.5, r_sel["umbral_ajustado"]],
                                            "t": ["0,5", "ajustado"]})).mark_rule(strokeDash=[4, 4]).encode(
                x="u:Q", color=alt.value("#64748b"))
            st.altair_chart((alt.Chart(cu).mark_line(point=True).encode(
                x=alt.X("umbral:Q", title="Umbral de probabilidad"), y=alt.Y("Valor:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Métrica:N", scale=alt.Scale(range=[AZUL, ROJO, VERDE]))) + regla)
                .properties(height=300), width="stretch")
            st.caption(f"Curva calculada en VALIDACIÓN (validación cruzada sobre el 80 % de entrenamiento), no en "
                       f"prueba. Bajar el umbral sube el recall y las falsas alarmas; subirlo mejora la precisión. "
                       f"Umbral que maximiza F1: {r_sel['umbral_ajustado']} → F1 en prueba "
                       f"{r_sel['f1_umbral_ajustado']:.3f} (con 0,5: {r_sel['f1']:.3f}).")
    else:
        st.warning("Ejecute python entrenar_modelo.py para generar la comparación de modelos.")

    st.divider()
    st.subheader("Modelo principal: Random Forest")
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
            tipo_imp = st.radio("Importancia de las variables",
                                ["Por permutación (prueba)", "Por impureza (entrenamiento)"], horizontal=True)
            clave = "importancia_permutacion" if tipo_imp.startswith("Por perm") else "importancia_variables"
            imp = pd.DataFrame(list(metricas.get(clave, metricas["importancia_variables"]).items()),
                               columns=["variable", "importancia"])
            imp["variable"] = imp["variable"].map(lambda v: NOMBRE_VAR.get(v, v))
            st.altair_chart(alt.Chart(imp).mark_bar(color=AZUL).encode(
                y=alt.Y("variable:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=220, labelOverlap=False, labelFontSize=11)),
                x=alt.X("importancia:Q", title="Importancia"),
            ).properties(height=360), width="stretch")
            st.caption("Permutación: cuánto baja el PR AUC en datos de prueba si se desordena esa variable "
                       "(recomendado en el curso). Impureza: cuánto la usa el bosque al entrenar. "
                       "Ninguna de las dos prueba causalidad.")
        if metricas.get("oob", {}).get("uso"):
            o = metricas["oob"]
            cuantas = ("ninguna de las" if o["fallas_con_estimacion_oob"] == 0
                       else f"solo {o['fallas_con_estimacion_oob']} de las")
            st.caption(f"Estimación OOB (fuera de bolsa): {cuantas} {o['fallas_entrenamiento']} fallas de "
                       f"entrenamiento queda fuera de alguna muestra bootstrap. {o['uso']}")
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
        "📈 Regresión lineal": "Haz una regresión lineal simple del torque según la velocidad y luego una "
                              "múltiple agregando temperaturas y desgaste. ¿Cuál es mejor?",
        "🧪 Comparar modelos": "Compara la regresión logística, el árbol de decisión y el Random Forest. "
                              "¿Cuál predice mejor las fallas?",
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
            st.markdown(md_agente(msg["content"]))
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
            st.markdown(md_agente(r["respuesta"]))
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
