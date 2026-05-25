from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.tools import tool


ESCALATION_FILE = Path("casos_escalados.json")


@tool
def buscar_pedido(pedido_id: str) -> str:
    """Busca el estado de un pedido por su ID. Ejemplo: buscar_pedido('PED-1234')."""
    pedidos: dict[str, dict[str, Any]] = {
        "PED-1234": {
            "estado": "enviado",
            "fecha_entrega": "15/05/2026",
            "total": 89.99,
            "email": "cliente@example.com",
        },
        "PED-5678": {
            "estado": "en preparacion",
            "fecha_entrega": "18/05/2026",
            "total": 45.50,
            "email": "ana@example.com",
        },
        "PED-9012": {
            "estado": "entregado",
            "fecha_entrega": "10/05/2026",
            "total": 129.00,
            "email": "marcos@example.com",
        },
        "PED-3456": {
            "estado": "retrasado",
            "fecha_entrega": "22/05/2026",
            "total": 64.75,
            "email": "sofia@example.com",
        },
    }

    pedido = pedidos.get(pedido_id.strip().upper())
    if not pedido:
        return f"Pedido {pedido_id} no encontrado."

    return json.dumps({"pedido_id": pedido_id.strip().upper(), **pedido}, ensure_ascii=False)


@tool
def calcular_reembolso(total: float, porcentaje: float) -> str:
    """Calcula el importe de un reembolso parcial a partir del total y porcentaje."""
    if total < 0:
        return "El total no puede ser negativo."
    if porcentaje < 0 or porcentaje > 100:
        return "El porcentaje debe estar entre 0 y 100."

    reembolso = round(total * porcentaje / 100, 2)
    return f"Reembolso del {porcentaje:g}% sobre {total:.2f} EUR: {reembolso:.2f} EUR."


@tool
def escalar_a_humano(motivo: str) -> str:
    """Registra un caso para que lo revise un agente humano."""
    caso = {
        "fecha": datetime.now(timezone.utc).isoformat(),
        "motivo": motivo.strip(),
        "estado": "pendiente",
    }

    casos = []
    if ESCALATION_FILE.exists():
        with ESCALATION_FILE.open("r", encoding="utf-8") as file:
            try:
                casos = json.load(file)
            except json.JSONDecodeError:
                casos = []

    casos.append(caso)
    with ESCALATION_FILE.open("w", encoding="utf-8") as file:
        json.dump(casos, file, ensure_ascii=False, indent=2)

    return "Caso escalado a un agente humano. El equipo revisara el motivo y contactara al cliente."
