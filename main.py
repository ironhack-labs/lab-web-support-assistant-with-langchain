import os
import operator
from typing import TypedDict, Annotated, Sequence, Any

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

# Reemplazos para usar Groq y Hugging Face local
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Elementos de LangGraph para el flujo y la memoria
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ── 1. Modelos de Entrada/Salida (FastAPI) ───────────────────────────────────

class MensajeRequest(BaseModel):
    session_id: str
    mensaje: str

app = FastAPI(title="Asistente de Soporte con LangGraph", version="1.0.0")

# ── 2. Estado del Agente (LangGraph) ─────────────────────────────────────────

class EstadoSoporte(TypedDict):
    mensajes: Annotated[Sequence[BaseMessage], operator.add]

# ── 3. Base de Conocimiento RAG (Hugging Face + Chroma) ──────────────────────

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# Conectamos a la base de datos local que generó tu ingestar.py
vectordb = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# ── 4. Tools del Asistente (Paso 2 del Enunciado) ────────────────────────────

@tool
def buscar_pedido(pedido_id: str) -> str:
    """Busca el estado de un pedido por su ID. Ejemplo: buscar_pedido('PED-1234')"""
    pedidos = {
        "PED-1234": {"estado": "enviado", "fecha_entrega": "15/05/2026", "total": 89.99},
        "PED-5678": {"estado": "en preparación", "fecha_entrega": "18/05/2026", "total": 45.50},
    }
    pedido = pedidos.get(pedido_id.upper())
    return str(pedido) if pedido else f"Pedido {pedido_id} no encontrado"

@tool
def calcular_reembolso(total: float, porcentaje: float) -> str:
    """Calcula el importe de un reembolso parcial."""
    reembolso = round(total * porcentaje / 100, 2)
    return f"Reembolso del {porcentaje}% sobre {total}€: {reembolso}€"

tools = [buscar_pedido, calcular_reembolso]

# ── 5. Configuración del Modelo (Groq) ───────────────────────────────────────

_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
modelo = ChatGroq(model=_model, temperature=0)
modelo_con_tools = modelo.bind_tools(tools)

# ── 6. Nodos y Lógica del Grafo (Paso 3 del Enunciado) ───────────────────────

def nodo_llm(estado: EstadoSoporte) -> dict:
    # Extraemos el último mensaje del usuario para buscar en el RAG
    ultimo_humano = next(
        (m.content for m in reversed(estado["mensajes"]) if isinstance(m, HumanMessage)),
        ""
    )
    
    # Buscamos en Chroma usando Hugging Face Embeddings
    docs = retriever.invoke(ultimo_humano)
    contexto = "\n".join(d.page_content for d in docs)

    system = SystemMessage(content=f"""Eres un asistente de soporte amable y preciso.
Usa las herramientas disponibles para consultar pedidos y calcular reembolsos.
Responde preguntas sobre políticas usando este contexto extraído de la empresa:
{contexto}
Si no tienes información en el contexto o en las herramientas, dilo claramente. No inventes datos.""")

    mensajes_con_system = [system] + list(estado["mensajes"])
    respuesta = modelo_con_tools.invoke(mensajes_con_system)
    return {"mensajes": [respuesta]}

def debe_continuar(estado: EstadoSoporte) -> str:
    ultimo = estado["mensajes"][-1]
    if hasattr(ultimo, "tool_calls") and ultimo.tool_calls:
        return "usar_tool"
    return END

# Construcción y compilación del flujo de LangGraph
nodo_tools = ToolNode(tools)
grafo = StateGraph(EstadoSoporte)

grafo.add_node("llm", nodo_llm)
grafo.add_node("tools", nodo_tools)
grafo.set_entry_point("llm")

grafo.add_conditional_edges("llm", debe_continuar, {"usar_tool": "tools", END: END})
grafo.add_edge("tools", "llm")

checkpointer = MemorySaver()
agente = grafo.compile(checkpointer=checkpointer)

# ── 7. Endpoints de FastAPI (Paso 4 del Enunciado) ───────────────────────────

@app.post("/chat")
def chat(request: MensajeRequest):
    # LangGraph asocia el thread_id automáticamente usando el MemorySaver de checkpoint
    config = {"configurable": {"thread_id": request.session_id}}
    
    resultado = agente.invoke(
        {"mensajes": [HumanMessage(content=request.mensaje)]},
        config=config
    )
    return {"respuesta": resultado["mensajes"][-1].content}

@app.delete("/chat/{session_id}")
def limpiar_sesion(session_id: str):
    return {"mensaje": f"Sesión {session_id} cerrada ficticiamente (MemorySaver local)"}