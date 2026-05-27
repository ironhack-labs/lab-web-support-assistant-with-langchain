# =============================================================================
# PASO 3 — AGENTE LANGGRAPH CON RAG + TOOLS + MEMORIA
# =============================================================================
# ARQUITECTURA GENERAL (flujo del grafo):
#
#   [Usuario] → [Nodo LLM] → ¿necesita tool? → SÍ → [Nodo Tools] → [Nodo LLM]
#                                             → NO → [END]
# =============================================================================

from typing import TypedDict, Annotated, Sequence
import operator
import os

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma          # ✅ nuevo paquete, sin deprecation warning
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

from tools import TOOLS

load_dotenv()  # Carga GROQ_API_KEY del .env


# =============================================================================
# ESTADO DEL AGENTE
# =============================================================================
# ⚠️  BUG CLÁSICO: La clave DEBE llamarse "messages" (inglés, no "mensajes").
# ToolNode es un componente prebuilt de LangGraph que busca exactamente la
# clave "messages" en el estado. Si la llamas de otra forma lanza:
#   "No message found in input"
# Este es el error más frecuente al traducir ejemplos al español.
# =============================================================================

class EstadoSoporte(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]  # ← "messages", no "mensajes"


# =============================================================================
# CONFIGURACIÓN RAG — HuggingFace embeddings (local, sin coste)
# =============================================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})


# =============================================================================
# MODELO LLM — Groq (gratis) con llama-3.3-70b
# =============================================================================

modelo = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)
modelo_con_tools = modelo.bind_tools(TOOLS)


# =============================================================================
# NODO LLM
# =============================================================================

def nodo_llm(estado: EstadoSoporte) -> dict:
    # Extraer último mensaje humano para RAG
    ultimo_humano = next(
        (m.content for m in reversed(estado["messages"])
         if isinstance(m, HumanMessage)),
        ""
    )

    # Recuperar chunks relevantes
    docs = retriever.invoke(ultimo_humano)
    contexto_rag = "\n---\n".join(d.page_content for d in docs)

    system = SystemMessage(content=f"""Eres un asistente de soporte al cliente amable, \
preciso y profesional de TiendaOnline S.L.

Tienes acceso a herramientas para consultar pedidos y calcular reembolsos.
Úsalas siempre que el usuario proporcione un ID de pedido o solicite un cálculo.

POLÍTICAS DE LA EMPRESA (usa SOLO esta información para responder sobre políticas):
{contexto_rag}

INSTRUCCIONES:
- Si no encuentras la respuesta en las políticas, dilo honestamente.
- No inventes datos de pedidos; usa siempre la herramienta buscar_pedido.
- Si el problema es complejo o el usuario está frustrado, usa escalar_a_humano.
- Responde siempre en español.""")

    mensajes_completos = [system] + list(estado["messages"])
    respuesta = modelo_con_tools.invoke(mensajes_completos)

    return {"messages": [respuesta]}  # ← clave "messages"


# =============================================================================
# ENRUTAMIENTO CONDICIONAL
# =============================================================================

def debe_continuar(estado: EstadoSoporte) -> str:
    ultimo_mensaje = estado["messages"][-1]
    if hasattr(ultimo_mensaje, "tool_calls") and ultimo_mensaje.tool_calls:
        return "usar_tool"
    return END


# =============================================================================
# CONSTRUCCIÓN DEL GRAFO
# =============================================================================

nodo_tools = ToolNode(TOOLS)

grafo = StateGraph(EstadoSoporte)
grafo.add_node("llm", nodo_llm)
grafo.add_node("tools", nodo_tools)
grafo.set_entry_point("llm")
grafo.add_conditional_edges(
    "llm",
    debe_continuar,
    {"usar_tool": "tools", END: END}
)
grafo.add_edge("tools", "llm")

checkpointer = MemorySaver()
agente = grafo.compile(checkpointer=checkpointer)

print("✅ Agente LangGraph compilado correctamente")