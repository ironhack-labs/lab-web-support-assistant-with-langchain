from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
import operator

from tools import buscar_pedido, calcular_reembolso, escalar_a_humano


class EstadoSoporte(TypedDict):
    mensajes: Annotated[Sequence[BaseMessage], operator.add]


# RAG local
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectordb.as_retriever(search_kwargs={"k": 3})


tools = [buscar_pedido, calcular_reembolso, escalar_a_humano]


def nodo_llm(estado: EstadoSoporte):
    ultimo = next(
        (m.content for m in reversed(estado["mensajes"]) if isinstance(m, HumanMessage)),
        ""
    )

    docs = retriever.invoke(ultimo)
    contexto = "\n".join(d.page_content for d in docs)

    system = SystemMessage(content=f"""
Eres un asistente de soporte.

Usa este contexto:
{contexto}

Si no sabes algo, dilo.
Usa tools si hace falta.
""")

    return {"mensajes": [system]}


def debe_continuar(estado):
    ultimo = estado["mensajes"][-1]
    if hasattr(ultimo, "tool_calls") and ultimo.tool_calls:
        return "tools"
    return END


nodo_tools = ToolNode(tools)

grafo = StateGraph(EstadoSoporte)

grafo.add_node("llm", nodo_llm)
grafo.add_node("tools", nodo_tools)

grafo.set_entry_point("llm")

grafo.add_conditional_edges(
    "llm",
    debe_continuar,
    {"tools": "tools", END: END}
)

grafo.add_edge("tools", "llm")

checkpointer = MemorySaver()

agente = grafo.compile(checkpointer=checkpointer)