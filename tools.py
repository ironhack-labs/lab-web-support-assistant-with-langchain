from langchain_core.tools import tool
import json


@tool
def buscar_pedido(pedido_id: str) -> str:
    """Busca el estado de un pedido por su ID"""
    pedidos = {
        "PED-1234": {"estado": "enviado", "total": 89.99},
        "PED-5678": {"estado": "en preparación", "total": 45.50},
    }

    pedido = pedidos.get(pedido_id.upper())
    return str(pedido) if pedido else "Pedido no encontrado"


@tool
def calcular_reembolso(total: float, porcentaje: float) -> str:
    """Calcula un reembolso según porcentaje"""
    return f"Reembolso: {round(total * porcentaje / 100, 2)}€"


@tool
def escalar_a_humano(motivo: str) -> str:
    """Escala el caso a un agente humano y lo guarda en un archivo"""
    data = {"motivo": motivo}

    with open("escalados.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")

    return "Caso escalado a humano"