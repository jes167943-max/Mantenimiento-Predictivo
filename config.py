"""Configuración central: lee las claves del .env (local) o de st.secrets (Streamlit Cloud)."""
import os
from dotenv import load_dotenv

load_dotenv()


def _leer(nombre: str, defecto: str = "") -> str:
    valor = os.getenv(nombre)
    if not valor:
        try:
            import streamlit as st
            valor = st.secrets.get(nombre)
        except Exception:
            valor = None
    return str(valor or defecto).strip()


SUPABASE_URL = _leer("SUPABASE_URL")
SUPABASE_KEY = _leer("SUPABASE_KEY")
GROQ_API_KEY = _leer("GROQ_API_KEY")
LLM_MODEL = _leer("LLM_MODEL", "openai/gpt-oss-20b")
TELEGRAM_BOT_TOKEN = _leer("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = _leer("TELEGRAM_CHAT_ID")

TABLA = "mantenimiento_predictivo"

CARPETA_REPORTES = os.path.join("outputs", "reportes")
CARPETA_GRAFICOS = os.path.join("outputs", "graficos")
os.makedirs(CARPETA_REPORTES, exist_ok=True)
os.makedirs(CARPETA_GRAFICOS, exist_ok=True)
