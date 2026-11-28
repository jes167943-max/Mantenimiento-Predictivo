"""Cliente único de Supabase y lectura completa de la tabla (con paginación)."""
import pandas as pd
from supabase import create_client

from config import SUPABASE_URL, SUPABASE_KEY, TABLA

_cliente = None

COLUMNAS_NUMERICAS = [
    "udi", "temp_aire_k", "temp_proceso_k", "temp_aire_c", "temp_proceso_c",
    "delta_temp_k", "velocidad_rpm", "torque_nm", "potencia_w", "desgaste_min",
    "sobreesfuerzo", "falla_maquina", "twf", "hdf", "pwf", "osf", "rnf",
]


def obtener_cliente():
    """Crea el cliente una sola vez y valida que existan las credenciales."""
    global _cliente
    if _cliente is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError(
                "Faltan SUPABASE_URL o SUPABASE_KEY. Revisa el archivo .env "
                "(local) o los Secrets de Streamlit Cloud."
            )
        _cliente = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _cliente


def leer_tabla(columnas: str = "*", tam_pagina: int = 1000) -> pd.DataFrame:
    """Lee TODA la tabla. Supabase entrega como máximo 1000 filas por consulta,
    por eso se pide por páginas (0-999, 1000-1999, ...) hasta terminar."""
    cliente = obtener_cliente()
    filas, inicio = [], 0
    while True:
        respuesta = (
            cliente.table(TABLA)
            .select(columnas)
            .order("udi")
            .range(inicio, inicio + tam_pagina - 1)
            .execute()
        )
        lote = respuesta.data or []
        filas.extend(lote)
        if len(lote) < tam_pagina:
            break
        inicio += tam_pagina

    df = pd.DataFrame(filas)
    for col in COLUMNAS_NUMERICAS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
