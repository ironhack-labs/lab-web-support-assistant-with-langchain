# =============================================================================
# PASO 2 — TOOLS DEL AGENTE
# =============================================================================
# CONCEPTO CLAVE: Tools en LangChain
# Una Tool es una función Python que el LLM puede decidir llamar cuando
# necesita datos que no tiene (estado de pedido, cálculos, APIs externas...).
# El decorador @tool hace tres cosas automáticamente:
#   1. Genera un JSON Schema a partir de los tipos e hints de la función
#   2. Usa el docstring como descripción para que el LLM sepa cuándo usarla
#   3. Envuelve la función en un objeto BaseTool compatible con LangGraph
#
# REGLA DE ORO: El docstring es el "contrato" entre tú y el LLM.
# Si está mal redactado, el LLM no sabrá cuándo ni cómo usarla.
# =============================================================================

import json
import os
from datetime import datetime
from langchain_core.tools import tool


# --- TOOL 1: BUSCAR PEDIDO ---
@tool
def buscar_pedido(pedido_id: str) -> str:
    """
    Busca el estado actual de un pedido por su ID.
    Úsala cuando el usuario pregunte por el estado, ubicación o
    fecha de entrega de un pedido. Ejemplo: buscar_pedido('PED-1234').
    El ID suele empezar por 'PED-' seguido de números.
    """
    # Simulación de base de datos de pedidos
    # En producción: llamada a API REST, consulta SQL, etc.
    pedidos = {
        "PED-1234": {
            "estado": "enviado",
            "fecha_entrega": "15/05/2026",
            "total": 89.99,
            "transportista": "MRW",
            "tracking": "MRW-9988776"
        },
        "PED-5678": {
            "estado": "en preparación",
            "fecha_entrega": "18/05/2026",
            "total": 45.50,
            "transportista": "Correos",
            "tracking": "Pendiente de asignación"
        },
        "PED-9999": {
            "estado": "entregado",
            "fecha_entrega": "10/05/2026",
            "total": 120.00,
            "transportista": "SEUR",
            "tracking": "SEUR-1122334"
        },
    }

    pedido = pedidos.get(pedido_id.upper().strip())
    if pedido:
        return (
            f"Pedido {pedido_id.upper()}:\n"
            f"  • Estado: {pedido['estado']}\n"
            f"  • Fecha de entrega estimada: {pedido['fecha_entrega']}\n"
            f"  • Total: {pedido['total']}€\n"
            f"  • Transportista: {pedido['transportista']}\n"
            f"  • Tracking: {pedido['tracking']}"
        )
    return f"No se encontró ningún pedido con ID '{pedido_id}'. Verifica el número e inténtalo de nuevo."


# --- TOOL 2: CALCULAR REEMBOLSO ---
@tool
def calcular_reembolso(total: float, porcentaje: float) -> str:
    """
    Calcula el importe exacto de un reembolso parcial o total.
    Úsala cuando el usuario quiera saber cuánto dinero recibirá de vuelta.
    Parámetros:
      - total: importe original del pedido en euros
      - porcentaje: porcentaje a reembolsar (0-100). Usa 100 para reembolso total.
    Ejemplo: calcular_reembolso(89.99, 50) para un reembolso del 50%.
    """
    # Validaciones básicas (el LLM puede pasar valores extraños)
    if not (0 <= porcentaje <= 100):
        return "Error: el porcentaje debe estar entre 0 y 100."
    if total < 0:
        return "Error: el total no puede ser negativo."

    reembolso = round(total * porcentaje / 100, 2)
    restante = round(total - reembolso, 2)

    return (
        f"Cálculo de reembolso:\n"
        f"  • Total original: {total}€\n"
        f"  • Porcentaje a reembolsar: {porcentaje}%\n"
        f"  • Importe a reembolsar: {reembolso}€\n"
        f"  • Importe retenido: {restante}€"
    )


# =============================================================================
# BONUS — TOOL 3: ESCALAR A HUMANO
# =============================================================================
# Esta tool registra casos que el bot no puede resolver en un archivo JSON.
# Patrón real: en producción escribiría a una tabla de DB o abriría un ticket
# en Zendesk/Jira Service Desk vía API.
# =============================================================================

CASOS_FILE = "casos_escalados.json"

@tool
def escalar_a_humano(motivo: str) -> str:
    """
    Escala la conversación a un agente humano cuando el problema es complejo,
    el usuario está frustrado, o el bot no puede resolver la incidencia.
    Úsala cuando: el usuario pida hablar con una persona, el problema sea
    urgente o sensible, o después de 2 intentos fallidos de resolver algo.
    Parámetro motivo: descripción breve del problema que requiere atención humana.
    """
    # Carga casos existentes o inicia lista vacía
    if os.path.exists(CASOS_FILE):
        with open(CASOS_FILE, "r", encoding="utf-8") as f:
            casos = json.load(f)
    else:
        casos = []

    # Registra el nuevo caso con timestamp
    nuevo_caso = {
        "id": f"CASO-{len(casos) + 1:04d}",
        "timestamp": datetime.now().isoformat(),
        "motivo": motivo,
        "estado": "pendiente"
    }
    casos.append(nuevo_caso)

    # Persiste en disco
    with open(CASOS_FILE, "w", encoding="utf-8") as f:
        json.dump(casos, f, ensure_ascii=False, indent=2)

    return (
        f"✅ Caso escalado correctamente.\n"
        f"  • ID del caso: {nuevo_caso['id']}\n"
        f"  • Motivo registrado: {motivo}\n"
        f"Un agente humano se pondrá en contacto contigo en menos de 24 horas."
    )


# Lista de todas las tools disponibles para importar en agente.py
# Mantener aquí la lista centralizada facilita añadir/quitar tools sin
# tocar el código del agente.
TOOLS = [buscar_pedido, calcular_reembolso, escalar_a_humano]