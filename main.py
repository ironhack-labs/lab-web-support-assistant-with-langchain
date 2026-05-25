from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from agente import agente, limpiar_memoria


app = FastAPI(title="Asistente de Soporte con LangChain", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MensajeRequest(BaseModel):
    session_id: str = Field(min_length=1, examples=["demo"])
    mensaje: str = Field(min_length=1, examples=["Cual es la politica de devoluciones?"])


def _config(session_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": session_id}}


def _serializar_mensaje(message: BaseMessage) -> dict[str, Any]:
    role = "assistant"
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, ToolMessage):
        role = "tool"
    elif isinstance(message, AIMessage):
        role = "assistant"

    return {
        "role": role,
        "content": message.content,
        "type": message.type,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
def chat(request: MensajeRequest) -> dict[str, str]:
    resultado = agente.invoke(
        {"mensajes": [HumanMessage(content=request.mensaje)]},
        config=_config(request.session_id),
    )
    respuesta = resultado["mensajes"][-1].content
    return {"respuesta": respuesta}


@app.get("/chat/{session_id}/historial")
def historial(session_id: str) -> dict[str, list[dict[str, Any]]]:
    estado = agente.get_state(_config(session_id))
    mensajes = estado.values.get("mensajes", []) if estado.values else []
    return {"mensajes": [_serializar_mensaje(mensaje) for mensaje in mensajes]}


@app.delete("/chat/{session_id}")
def limpiar_sesion(session_id: str) -> dict[str, str]:
    deleted = limpiar_memoria(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Sesion no encontrada o no se pudo limpiar.")
    return {"mensaje": f"Sesion {session_id} cerrada"}
