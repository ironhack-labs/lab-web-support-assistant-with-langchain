from __future__ import annotations

import operator
import os
import re
from pathlib import Path
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from embeddings import HashEmbeddings
from tools import buscar_pedido, calcular_reembolso, escalar_a_humano


load_dotenv()

CHROMA_DIR = Path("chroma_db")
POLICIES_FILE = Path("politicas.txt")
TOKEN_RE = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9]+")
REFUND_RE = re.compile(
    r"(?P<porcentaje>\d+(?:[.,]\d+)?)\s*%.*?(?:sobre|de)\s*(?P<total>\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)


def configurar_groq_api_key() -> None:
    if os.getenv("GROQ_API_KEY"):
        return

    legacy_key = os.getenv("OPENAI_API_KEY", "")
    if legacy_key.startswith("gsk_"):
        os.environ["GROQ_API_KEY"] = legacy_key


class EstadoSoporte(TypedDict):
    mensajes: Annotated[Sequence[BaseMessage], operator.add]


def buscar_politicas_por_keywords(query: str, limit: int = 3) -> list[str]:
    if not POLICIES_FILE.exists():
        return []

    query_tokens = {token.lower() for token in TOKEN_RE.findall(query) if len(token) > 3}
    if not query_tokens:
        return []

    politicas = [block.strip() for block in POLICIES_FILE.read_text(encoding="utf-8").split("\n\n")]
    scored: list[tuple[int, str]] = []

    for politica in politicas:
        policy_tokens = {token.lower() for token in TOKEN_RE.findall(politica)}
        score = len(query_tokens & policy_tokens)
        if score:
            scored.append((score, politica))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [politica for _, politica in scored[:limit]]


def responder_reembolso_si_aplica(query: str) -> AIMessage | None:
    if "reembolso" not in query.lower():
        return None

    match = REFUND_RE.search(query)
    if not match:
        return None

    porcentaje = float(match.group("porcentaje").replace(",", "."))
    total = float(match.group("total").replace(",", "."))
    resultado = calcular_reembolso.invoke({"total": total, "porcentaje": porcentaje})
    return AIMessage(content=resultado)


embeddings = HashEmbeddings()
vectordb = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

tools = [buscar_pedido, calcular_reembolso, escalar_a_humano]
configurar_groq_api_key()
modelo = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0)
modelo_con_tools = modelo.bind_tools(tools)


def nodo_llm(estado: EstadoSoporte) -> dict[str, list[BaseMessage]]:
    ultimo_humano = next(
        (m.content for m in reversed(estado["mensajes"]) if isinstance(m, HumanMessage)),
        "",
    )
    respuesta_reembolso = responder_reembolso_si_aplica(str(ultimo_humano))
    if respuesta_reembolso:
        return {"mensajes": [respuesta_reembolso]}

    docs = retriever.invoke(str(ultimo_humano))
    contexto_rag = [doc.page_content for doc in docs]
    contexto_keywords = buscar_politicas_por_keywords(str(ultimo_humano))
    contexto = "\n\n".join([*contexto_keywords, *contexto_rag])

    system = SystemMessage(
        content=f"""Eres un asistente de soporte al cliente amable, breve y preciso.
Usa las herramientas disponibles cuando el cliente pregunte por pedidos, reembolsos o escalado humano.
Responde preguntas sobre politicas usando exclusivamente este contexto recuperado:

{contexto}

Reglas:
- Para buscar pedidos, siempre usa la herramienta buscar_pedido.
- Para calcular reembolsos, siempre usa la herramienta calcular_reembolso.
- Para escalar casos a soporte humano, siempre usa la herramienta escalar_a_humano.
- Si el contexto no contiene la respuesta, dilo claramente y ofrece escalar a humano si procede.
- No inventes estados de pedidos, importes, fechas ni condiciones comerciales.
- No escribas llamadas de herramientas como texto. Si necesitas una herramienta, usala mediante tool calling.
- Antes de compartir datos sensibles de un pedido, pide el ID del pedido y el correo asociado si falta informacion.
- Mantén continuidad con la conversacion previa de la misma sesion."""
    )

    respuesta = modelo_con_tools.invoke([system, *list(estado["mensajes"])])
    return {"mensajes": [respuesta]}


def debe_continuar(estado: EstadoSoporte) -> str:
    ultimo = estado["mensajes"][-1]
    if getattr(ultimo, "tool_calls", None):
        return "usar_tool"
    return END


nodo_tools = ToolNode(tools, messages_key="mensajes")

grafo = StateGraph(EstadoSoporte)
grafo.add_node("llm", nodo_llm)
grafo.add_node("tools", nodo_tools)
grafo.set_entry_point("llm")
grafo.add_conditional_edges("llm", debe_continuar, {"usar_tool": "tools", END: END})
grafo.add_edge("tools", "llm")

checkpointer = MemorySaver()
agente = grafo.compile(checkpointer=checkpointer)


def limpiar_memoria(session_id: str) -> bool:
    """Borra una sesion del MemorySaver cuando la version instalada expone almacenamiento interno."""
    storage = getattr(checkpointer, "storage", None)
    writes = getattr(checkpointer, "writes", None)
    removed = False

    if isinstance(storage, dict) and session_id in storage:
        storage.pop(session_id, None)
        removed = True

    if isinstance(writes, dict):
        keys_to_delete = [key for key in writes if isinstance(key, tuple) and key[0] == session_id]
        for key in keys_to_delete:
            writes.pop(key, None)
            removed = True

    return removed
