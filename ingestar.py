from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Cargar el documento de políticas
loader = TextLoader("data/politicas.txt", encoding="utf-8")
docs = loader.load()

# 2. Romper el texto en fragmentos (chunks)
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(docs)

# 3. Configurar los embeddings locales y gratuitos de Hugging Face
model_name = "BAAI/bge-small-zh-v1.5"
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}

embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

# 4. Crear la base de datos vectorial y guardar en disco duro de forma automática
print("Generando embeddings en local e indexando en Chroma...")
vectordb = Chroma.from_documents(
    documents=chunks, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)

print(f"¡Hecho! Indexados {len(chunks)} chunks en la carpeta './chroma_db'")