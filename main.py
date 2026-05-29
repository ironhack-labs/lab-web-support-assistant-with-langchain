from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from agente import agente # Importamos el agente desde nuestro archivo

app = FastAPI(title="API Asistente de Soporte con LangChain")

class MensajeRequest(BaseModel):
    session_id: str
    mensaje: str

@app.post("/chat")
def chat(request: MensajeRequest):
    # La configuración con el thread_id asegura que cada sesión mantenga su historial independiente
    config = {"configurable": {"thread_id": request.session_id}}
    resultado = agente.invoke(
        {"mensajes": [HumanMessage(content=request.mensaje)]},
        config=config
    )
    return {"respuesta": resultado["mensajes"][-1].content}

@app.delete("/chat/{session_id}")
def limpiar_sesion(session_id: str):
    # El MemorySaver no expone borrado directo en este ejemplo
    return {"mensaje": f"Sesión {session_id} cerrada"}
