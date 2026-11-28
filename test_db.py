"""T02 - Prueba de conexión: debe imprimir 10000 registros y 339 fallas."""
from servicios.supabase_client import leer_tabla

df = leer_tabla()
print(f"{len(df)} registros, {int(df['falla_maquina'].sum())} fallas")
print("Por tipo:", df["tipo"].value_counts().to_dict())

if len(df) == 10000 and int(df["falla_maquina"].sum()) == 339:
    print("CONEXION CORRECTA: los datos coinciden con el CSV original.")
else:
    print("ATENCION: los numeros no coinciden con lo esperado (10000 y 339).")
