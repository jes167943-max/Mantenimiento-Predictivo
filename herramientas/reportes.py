"""T06 - Gráficos (Matplotlib), reporte PDF (ReportLab) y envío por Telegram."""
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

import config
from herramientas import consultas as c

GRAFICOS = ("pareto", "tasa_por_tipo", "falla_vs_normal", "torque_vs_velocidad")
AZUL, ROJO, GRIS = "#2563eb", "#dc2626", "#94a3b8"
_ultimo = {"grafico": None, "pdf": None}
ZONA_LIMA = ZoneInfo("America/Lima")  # Streamlit Cloud usa UTC; el reporte debe mostrar la hora de Perú


def _ahora():
    return datetime.now(ZONA_LIMA)


def _marca():
    return _ahora().strftime("%Y%m%d_%H%M%S")


def generar_grafico(tipo_grafico: str = "pareto") -> dict:
    """Crea un PNG en outputs/graficos. tipo_grafico: pareto, tasa_por_tipo,
    falla_vs_normal o torque_vs_velocidad."""
    if tipo_grafico not in GRAFICOS:
        return {"error": f"Gráfico '{tipo_grafico}' no válido. Opciones: {', '.join(GRAFICOS)}."}
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)

    if tipo_grafico == "pareto":
        p = c.pareto_modos_falla()
        modos = [x["modo"] for x in p]
        ax.bar(modos, [x["casos"] for x in p], color=AZUL)
        ax.set_ylabel("Casos")
        ax2 = ax.twinx()
        ax2.plot(modos, [x["acumulado"] for x in p], color=ROJO, marker="o")
        ax2.axhline(80, color=GRIS, linestyle="--", linewidth=1)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("% acumulado")
        ax.set_title("Pareto de modos de falla")
    elif tipo_grafico == "tasa_por_tipo":
        t = c.comparar_tipos()
        barras = ax.bar([f"{x['tipo']} ({x['calidad']})" for x in t],
                        [x["tasa_falla_pct"] for x in t], color=AZUL)
        ax.bar_label(barras, fmt="%.2f %%")
        ax.set_ylabel("Tasa de falla (%)")
        ax.set_title("Tasa de falla por calidad del producto")
    elif tipo_grafico == "falla_vs_normal":
        f = c.comparar_falla_vs_normal()
        ax.barh([x["descripcion"] for x in f], [x["diferencia_pct"] for x in f],
                color=[ROJO if x["diferencia_pct"] > 0 else AZUL for x in f])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Diferencia del promedio con falla vs. sin falla (%)")
        ax.set_title("¿En qué se diferencian los equipos que fallan?")
    else:
        df = c._datos()
        normal, falla = df[df.falla_maquina == 0], df[df.falla_maquina == 1]
        ax.scatter(normal.velocidad_rpm, normal.torque_nm, s=4, alpha=0.3, color=GRIS, label="Sin falla")
        ax.scatter(falla.velocidad_rpm, falla.torque_nm, s=12, color=ROJO, label="Con falla")
        ax.set_xlabel("Velocidad (rpm)")
        ax.set_ylabel("Torque (Nm)")
        ax.legend()
        ax.set_title("Torque vs. velocidad: zonas de falla")

    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    ruta = os.path.join(config.CARPETA_GRAFICOS, f"{tipo_grafico}_{_marca()}.png")
    fig.savefig(ruta)
    plt.close(fig)
    _ultimo["grafico"] = ruta
    return {"ruta": ruta, "tipo_grafico": tipo_grafico}


def _tabla(filas, anchos=None):
    t = Table(filas, colWidths=anchos)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
    ]))
    return t


def hallazgos_principales() -> list:
    """Frases de conclusión armadas por Python a partir de los datos (sin texto libre del LLM)."""
    p = c.pareto_modos_falla()
    t = sorted(c.comparar_tipos(), key=lambda x: -x["tasa_falla_pct"])
    dif = sorted(c.comparar_falla_vs_normal(), key=lambda x: -(x["diferencia_pct"] or 0))
    frases = [
        f"Los modos {p[0]['modo']}, {p[1]['modo']} y {p[2]['modo']} explican el "
        f"{p[2]['acumulado']} % de los casos de falla: son la prioridad del plan de mantenimiento.",
        f"La tasa de falla es mayor en el tipo {t[0]['tipo']} (calidad {t[0]['calidad'].lower()}, "
        f"{t[0]['tasa_falla_pct']} %) y menor en el tipo {t[-1]['tipo']} "
        f"(calidad {t[-1]['calidad'].lower()}, {t[-1]['tasa_falla_pct']} %).",
        f"Los equipos con falla presentan, en promedio, {dif[0]['diferencia_pct']} % más de "
        f"{dif[0]['descripcion'].lower()} y {dif[1]['diferencia_pct']} % más de "
        f"{dif[1]['descripcion'].lower()} que los equipos sin falla (asociación, no causalidad).",
    ]
    ruta_metricas = os.path.join("modelos", "metricas.json")
    if os.path.exists(ruta_metricas):
        with open(ruta_metricas, encoding="utf-8") as f:
            m = json.load(f)
        frases.append(f"El modelo predictivo detectó {m['matriz_confusion']['verdaderos_positivos']} "
                      f"de {m['fallas_en_prueba']} fallas del conjunto de prueba (recall {m['recall']}).")
    return frases


def generar_pdf(pregunta: str) -> dict:
    """Reporte ejecutivo A4. TODAS las cifras y conclusiones las calcula Python;
    el modelo de lenguaje solo aporta el texto de la consulta."""
    estilos = getSampleStyleSheet()
    ruta = os.path.join(config.CARPETA_REPORTES, f"Reporte_Mantenimiento_{_marca()}.pdf")
    doc = SimpleDocTemplate(ruta, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    k = c.kpis_generales()
    e = []
    e.append(Paragraph("Reporte de Mantenimiento Predictivo", estilos["Title"]))
    e.append(Paragraph(f"Consulta: {pregunta or '-'}<br/>Emitido: "
                       f"{_ahora().strftime('%d/%m/%Y %H:%M')} (hora de Lima) - Fuente: Supabase "
                       f"(tabla {config.TABLA}, conjunto AI4I 2020)", estilos["Normal"]))
    e.append(Spacer(1, 10))

    e.append(Paragraph("1. Indicadores generales", estilos["Heading2"]))
    e.append(_tabla([["Registros", "Fallas", "Tasa de falla", "Torque prom.", "Desgaste prom."],
                     [f"{k['registros']:,}", k["fallas"], f"{k['tasa_falla_pct']} %",
                      f"{k['promedios']['torque_nm']} Nm", f"{k['promedios']['desgaste_min']} min"]]))

    e.append(Paragraph("2. Modos de falla (Pareto)", estilos["Heading2"]))
    e.append(_tabla([["Modo", "Descripción", "Casos", "%", "% acumulado"]] +
                    [[x["modo"], x["descripcion"].split(" - ")[1], x["casos"], x["porcentaje"],
                      x["acumulado"]] for x in c.pareto_modos_falla()]))

    e.append(Paragraph("3. Tasa de falla por calidad del producto", estilos["Heading2"]))
    e.append(_tabla([["Tipo", "Calidad", "Registros", "Fallas", "Tasa (%)"]] +
                    [[x["tipo"], x["calidad"], x["registros"], x["fallas"], x["tasa_falla_pct"]]
                     for x in c.comparar_tipos()]))

    ruta_metricas = os.path.join("modelos", "metricas.json")
    if os.path.exists(ruta_metricas):
        with open(ruta_metricas, encoding="utf-8") as f:
            m = json.load(f)
        e.append(Paragraph("4. Desempeño del modelo predictivo (20 % de prueba)", estilos["Heading2"]))
        e.append(_tabla([["Recall", "Precisión", "F1", "ROC AUC", "Fallas detectadas"],
                         [m["recall"], m["precision"], m["f1"], m["roc_auc"],
                          f"{m['matriz_confusion']['verdaderos_positivos']} de {m['fallas_en_prueba']}"]]))

    grafico = _ultimo["grafico"] if _ultimo["grafico"] and os.path.exists(_ultimo["grafico"]) \
        else generar_grafico("pareto")["ruta"]
    e.append(KeepTogether([Paragraph("5. Visualización", estilos["Heading2"]),
                           Image(grafico, width=16 * cm, height=9 * cm)]))

    e.append(Paragraph("6. Hallazgos principales", estilos["Heading2"]))
    for frase in hallazgos_principales():
        e.append(Paragraph(f"• {frase}", estilos["Normal"]))
        e.append(Spacer(1, 3))

    e.append(Spacer(1, 10))
    e.append(Paragraph("Validación: todas las cifras y conclusiones de este reporte fueron calculadas "
                       "con Python (pandas / scikit-learn) sobre la base de datos; el modelo de "
                       "lenguaje no escribe cifras en el reporte.", estilos["Italic"]))
    doc.build(e)
    _ultimo["pdf"] = ruta
    return {"ruta": ruta}


def ultimo_archivo(tipo: str):
    return _ultimo.get(tipo)


def enviar_telegram(mensaje: str, ruta_archivo: str = "") -> dict:
    """Envía un mensaje y, opcionalmente, un archivo de la carpeta outputs/."""
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        return {"error": "Faltan TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID en la configuración."}
    if ruta_archivo:
        real = os.path.realpath(ruta_archivo)
        if not real.startswith(os.path.realpath("outputs") + os.sep) or not os.path.exists(real):
            return {"error": "Solo se pueden enviar archivos existentes de la carpeta outputs/."}
    base = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}"
    try:
        r = requests.post(f"{base}/sendMessage",
                          data={"chat_id": config.TELEGRAM_CHAT_ID, "text": mensaje[:4000]}, timeout=15)
        if not r.ok:
            return {"error": f"Telegram rechazó el mensaje ({r.status_code})."}
        if ruta_archivo:
            with open(ruta_archivo, "rb") as f:
                r = requests.post(f"{base}/sendDocument", data={"chat_id": config.TELEGRAM_CHAT_ID},
                                  files={"document": f}, timeout=30)
            if not r.ok:
                return {"error": f"Telegram rechazó el archivo ({r.status_code})."}
    except requests.RequestException as ex:
        return {"error": f"No se pudo conectar con Telegram: {ex.__class__.__name__}"}
    return {"enviado": True, "archivo": os.path.basename(ruta_archivo) if ruta_archivo else None}
