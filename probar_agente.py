"""Prueba del agente desde el CMD:  python probar_agente.py "tu pregunta" """
import sys

from agente import consultar_agente

pregunta = " ".join(sys.argv[1:]) or "¿Cuál es la tasa de falla por tipo de producto?"
print(f"\nPREGUNTA: {pregunta}\n")
r = consultar_agente(pregunta)
print("HERRAMIENTAS EJECUTADAS:")
for t in r["trazas"]:
    print(f"  [{'OK' if t['ok'] else 'ERROR'}] {t['herramienta']} {t['argumentos']}")
if not r["trazas"]:
    print("  (ninguna)")
print(f"\nRESPUESTA DEL AGENTE:\n{r['respuesta']}\n")
