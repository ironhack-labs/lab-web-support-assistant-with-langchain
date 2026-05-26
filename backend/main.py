import os
import operator
from typing import TypedDict, Annotated, Sequence

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# -- Ingestión (solo si chroma_db no existe o está vacío)
DB_PATH = "./chroma_db"
db_ready = os.path.exists(os.path.join(DB_PATH, "chroma.sqlite3"))

embeddings = FastEmbedEmbeddings()

if not db_ready:
    loader = TextLoader("politicas.txt", encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_PATH)
    print(f"Indexados {len(chunks)} chunks")
else:
    vectordb = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    print("chroma_db ya existe, omitiendo ingestión")

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# -- Tools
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

# -- Agente LangGraph
class EstadoSoporte(TypedDict):
    mensajes: Annotated[Sequence[BaseMessage], operator.add]

tools = [buscar_pedido, calcular_reembolso]
modelo = ChatGroq(
    model=os.getenv("GROQ_MODEL", "llama3-8b-8192"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)
modelo_con_tools = modelo.bind_tools(tools)

def nodo_llm(estado: EstadoSoporte) -> dict:
    ultimo_humano = next(
        (m.content for m in reversed(estado["mensajes"]) if isinstance(m, HumanMessage)),
        ""
    )
    docs = retriever.invoke(ultimo_humano)
    contexto = "\n".join(d.page_content for d in docs)

    system = SystemMessage(content=f"""You are a helpful and accurate customer support assistant for an online store.

Use the available tools to look up orders and calculate refunds.

When the user asks about any topic (returns, shipping, warranty, payments, etc.), ALWAYS answer using the relevant information from the following context:

{contexto}

Reply in English. Be complete and helpful. Only say you don't have information if the context is completely empty and the topic is not covered at all.""")

    mensajes_con_system = [system] + list(estado["mensajes"])
    respuesta = modelo_con_tools.invoke(mensajes_con_system)
    return {"mensajes": [respuesta]}

def debe_continuar(estado: EstadoSoporte) -> str:
    ultimo = estado["mensajes"][-1]
    if hasattr(ultimo, "tool_calls") and ultimo.tool_calls:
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

# -- FastAPI
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class MensajeRequest(BaseModel):
    session_id: str
    mensaje: str

@app.post("/chat")
def chat(request: MensajeRequest):
    config = {"configurable": {"thread_id": request.session_id}}
    resultado = agente.invoke(
        {"mensajes": [HumanMessage(content=request.mensaje)]},
        config=config
    )
    mensajes = resultado["mensajes"]
    respuesta = mensajes[-1].content
    tool_usado = any(
        hasattr(m, "tool_calls") and m.tool_calls
        for m in mensajes
    )
    return {"respuesta": respuesta, "tool_usado": tool_usado}

@app.delete("/chat/{session_id}")
def limpiar_sesion(session_id: str):
    # MemorySaver no expone borrado directo; en producción usar PostgresCheckpointer
    return {"mensaje": f"Sesión {session_id} cerrada"}
