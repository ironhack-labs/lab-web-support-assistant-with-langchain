# =============================================================================
# PASO 1 — INGESTIÓN RAG EN CHROMADB
# =============================================================================
# CONCEPTO CLAVE: RAG (Retrieval-Augmented Generation)
# En lugar de meter TODO el texto en el prompt (caro y limitado por tokens),
# fragmentamos el documento, lo convertimos en vectores (embeddings) y los
# guardamos en una base de datos vectorial (ChromaDB).
# Cuando el usuario pregunta, buscamos los fragmentos más SIMILARES y solo
# esos van al prompt. Resultado: contexto relevante + ahorro de tokens.
#
# CONFIGURACIÓN: Grok (xAI) como LLM + HuggingFace para embeddings
# xAI a día de hoy NO tiene modelo de embeddings propio, por eso usamos
# HuggingFace con un modelo multilingüe que funciona muy bien en español.
# La ventaja: los embeddings son LOCALES (se ejecutan en tu máquina),
# sin coste de API y sin límite de rate.
# =============================================================================

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # pip install langchain-huggingface sentence-transformers
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()  # Carga GROQ_API_KEY del .env

# --- CARGA DEL DOCUMENTO ---
loader = TextLoader("politicas.txt", encoding="utf-8")
docs = loader.load()
print(f"Documento cargado: {len(docs)} doc(s)")

# --- CHUNKING (FRAGMENTACIÓN) ---
# CONCEPTO CLAVE: chunk_size y chunk_overlap
# - chunk_size=500: cada fragmento tiene ~500 caracteres
# - chunk_overlap=100: los últimos 100 chars del chunk anterior se repiten
#   en el inicio del siguiente. Esto evita que una política quede "cortada"
#   en la frontera entre dos chunks, perdiendo contexto.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_documents(docs)
print(f"Chunks generados: {len(chunks)}")

# --- EMBEDDINGS CON HUGGINGFACE (LOCAL, GRATIS) ---
# CONCEPTO CLAVE: embeddings locales vs API
# HuggingFace descarga el modelo la primera vez (~90MB) y lo cachea en disco.
# Las ejecuciones siguientes son instantáneas y sin coste.
#
# Modelo elegido: paraphrase-multilingual-MiniLM-L12-v2
# - Soporte nativo para español (y 50+ idiomas más)
# - Ligero (118MB) pero con buena calidad semántica para FAQs/políticas
# - Alternativa más potente: "intfloat/multilingual-e5-large" (560MB)
print("Cargando modelo de embeddings HuggingFace (primera vez puede tardar ~30s)...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},   # Cambia a "cuda" si tienes GPU nvidia
    encode_kwargs={"normalize_embeddings": True}  # Normalizar mejora la búsqueda coseno
)

# --- VECTORSTORE (CHROMADB) ---
# ⚠️  IMPORTANTE: Si ya tienes un ./chroma_db creado con OpenAI embeddings,
# BÓRRALO antes de re-indexar. Los vectores de distintos modelos son
# incompatibles entre sí (dimensiones y espacio vectorial diferentes).
#   rm -rf ./chroma_db   (Linux/Mac)
#   rmdir /s /q chroma_db   (Windows)
vectordb = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="./chroma_db"
)

print(f"✅ Indexados {len(chunks)} chunks en ./chroma_db")
print("Ya puedes ejecutar: uvicorn main:app --reload")