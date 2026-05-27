# =============================================================================
# PASO 4 — API FASTAPI
# =============================================================================
# CONCEPTO CLAVE: Por qué FastAPI + LangGraph
# FastAPI gestiona las peticiones HTTP concurrentes (async).
# LangGraph gestiona el estado de cada conversación (por thread_id).
# La combinación permite servir múltiples usuarios simultáneos, cada uno
# con su propia memoria de conversación aislada.
#
# FLUJO DE UNA PETICIÓN:
#   POST /chat → FastAPI valida el body → invoca agente con thread_id →
#   LangGraph carga estado de esa sesión → LLM+RAG+Tools → devuelve respuesta
#   → FastAPI serializa a JSON → cliente recibe respuesta
# =============================================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# Importamos el agente ya compilado (con su checkpointer incluido)
from agente import agente

app = FastAPI(
    title="Asistente de Soporte TiendaOnline",
    description="API de soporte al cliente con RAG, memoria y tools",
    version="1.0.0"
)


# =============================================================================
# MODELOS PYDANTIC
# =============================================================================
# CONCEPTO CLAVE: Pydantic en FastAPI
# Los modelos Pydantic hacen validación automática del body de la petición.
# Si el cliente envía un JSON con campos que no existen o del tipo incorrecto,
# FastAPI devuelve un 422 Unprocessable Entity con detalles del error.
# =============================================================================

class MensajeRequest(BaseModel):
    session_id: str = Field(
        ...,
        description="ID único de la sesión del usuario",
        example="user-abc-123"
    )
    mensaje: str = Field(
        ...,
        description="Mensaje del usuario",
        example="¿Cuál es el estado del pedido PED-1234?"
    )

class MensajeResponse(BaseModel):
    session_id: str
    respuesta: str

class HistorialResponse(BaseModel):
    session_id: str
    mensajes: list[dict]


# =============================================================================
# ENDPOINT PRINCIPAL: POST /chat
# =============================================================================
# CONCEPTO CLAVE: config con thread_id
# El thread_id es la clave que MemorySaver usa para aislar sesiones.
# Dos usuarios con thread_ids diferentes tienen historiales completamente
# separados aunque usen el mismo servidor simultáneamente.
# =============================================================================

@app.post("/chat", response_model=MensajeResponse)
def chat(request: MensajeRequest):
    """
    Envía un mensaje al asistente de soporte.
    Mantiene el contexto de la conversación por session_id.
    """
    # El config es la forma de decirle a LangGraph qué "hilo" de memoria usar
    config = {"configurable": {"thread_id": request.session_id}}

    try:
        resultado = agente.invoke(
            {"messages": [HumanMessage(content=request.mensaje)]},
            config=config
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error del agente: {str(e)}")

    # El último mensaje del estado es siempre la respuesta final del LLM
    respuesta = resultado["messages"][-1].content

    return MensajeResponse(
        session_id=request.session_id,
        respuesta=respuesta
    )


# =============================================================================
# ENDPOINT: DELETE /chat/{session_id}
# =============================================================================
# NOTA PEDAGÓGICA: MemorySaver no expone un método de borrado directo.
# En producción con PostgresSaver sí podríamos hacer DELETE de las filas
# correspondientes al thread_id. Aquí devolvemos confirmación informativa.
# =============================================================================

@app.delete("/chat/{session_id}")
def limpiar_sesion(session_id: str):
    """
    Cierra y limpia la sesión del usuario.
    Con MemorySaver el borrado real requiere reiniciar el servidor.
    Con PostgresSaver se eliminarían las filas del thread_id en BD.
    """
    return {
        "mensaje": f"Sesión {session_id} marcada como cerrada.",
        "nota": "Con MemorySaver en producción usar PostgresSaver para borrado real."
    }


# =============================================================================
# BONUS — ENDPOINT: GET /chat/{session_id}/historial
# =============================================================================
# CONCEPTO CLAVE: Acceder al estado guardado por el checkpointer
# agente.get_state() devuelve el StateSnapshot del thread_id indicado.
# Contiene el estado completo del grafo: mensajes, metadatos, timestamps, etc.
# Muy útil para auditoría, debug y mostrar el historial al usuario.
# =============================================================================

@app.get("/chat/{session_id}/historial", response_model=HistorialResponse)
def obtener_historial(session_id: str):
    """
    [BONUS] Devuelve el historial completo de mensajes de una sesión.
    Útil para mostrar la conversación previa al usuario al reconectar.
    """
    config = {"configurable": {"thread_id": session_id}}

    # get_state() recupera el snapshot del estado guardado por MemorySaver
    estado = agente.get_state(config)

    if not estado or not estado.values:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró historial para la sesión '{session_id}'"
        )

    mensajes_raw = estado.values.get("messages", [])
    historial = []

    for msg in mensajes_raw:
        # Serializamos cada tipo de mensaje de forma legible
        if isinstance(msg, HumanMessage):
            historial.append({"rol": "usuario", "contenido": msg.content})
        elif isinstance(msg, AIMessage):
            # Si el AIMessage tiene tool_calls, lo indicamos en el historial
            if msg.tool_calls:
                tools_llamadas = [tc["name"] for tc in msg.tool_calls]
                historial.append({
                    "rol": "asistente",
                    "contenido": f"[Llamando tools: {', '.join(tools_llamadas)}]"
                })
            else:
                historial.append({"rol": "asistente", "contenido": msg.content})
        elif isinstance(msg, ToolMessage):
            historial.append({
                "rol": "tool",
                "tool_name": msg.name if hasattr(msg, 'name') else "desconocida",
                "contenido": msg.content
            })

    return HistorialResponse(
        session_id=session_id,
        mensajes=historial
    )


# =============================================================================
# ENDPOINT DE SALUD
# =============================================================================
# Buena práctica: siempre tener un /health para monitorización (k8s, Docker...)

@app.get("/health")
def health_check():
    return {"status": "ok", "servicio": "soporte-asistente-v1"}


# =============================================================================
# ARRANQUE LOCAL
# =============================================================================
# Para ejecutar: uvicorn main:app --reload --port 8000
# Docs interactivas (Swagger): http://localhost:8000/docs
# Docs alternativas (ReDoc):   http://localhost:8000/redoc
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)