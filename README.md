![logo_ironhack_blue 7](https://user-images.githubusercontent.com/23629340/40541063-a07a0a8a-601a-11e8-91b5-2f13e4e6b441.png)

# Lab | Asistente de Soporte con LangChain Completo

Solucion completa del lab: asistente de soporte con RAG, memoria por sesion, tools, LangGraph, API FastAPI, Groq y frontend en Vue.

## Funcionalidades

- RAG con `politicas.txt`, ChromaDB y embeddings locales.
- Memoria conversacional separada por `session_id`.
- Tools para buscar pedidos, calcular reembolsos y escalar casos a humano.
- LLM servido por Groq.
- API HTTP con FastAPI.
- Frontend Vue para probar conversaciones, sesiones e historial.

## Estructura

```text
.
├── agente.py              # Grafo LangGraph con RAG, tools y memoria
├── ingestar.py            # Ingesta de politicas en ChromaDB
├── main.py                # API FastAPI
├── politicas.txt          # Base de conocimiento con mas de 10 politicas
├── tools.py               # Tools del asistente
├── requirements.txt       # Dependencias Python
├── .env.example           # Variables de entorno
└── frontend/              # Cliente Vue + Vite
```

## Requisitos

- Python 3.10+
- Node.js 18+
- Una API key de Groq

## Configuracion

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edita `.env` y coloca tu clave:

```bash
GROQ_API_KEY=tu_api_key_de_groq
GROQ_MODEL=llama-3.3-70b-versatile
```

No uses `OPENAI_API_KEY` para Groq. Las claves de Groq empiezan normalmente por `gsk_` y deben ir en `GROQ_API_KEY`.

## Ingestar la base de conocimiento

Ejecuta este paso antes de arrancar la API:

```bash
python ingestar.py
```

Esto crea la carpeta `chroma_db/` con embeddings locales de las politicas, sin llamar a OpenAI.

## Arrancar la API

```bash
venv/bin/python -m uvicorn main:app --port 8010
```

La API queda disponible en `http://localhost:8010`.

Endpoints principales:

- `GET /health`
- `POST /chat`
- `GET /chat/{session_id}/historial`
- `DELETE /chat/{session_id}`

Ejemplo:

```bash
curl -X POST http://localhost:8010/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo","mensaje":"Cual es la politica de devoluciones?"}'
```

## Arrancar el frontend Vue

```bash
cd frontend
npm install
npm run dev
```

Abre `http://localhost:5173`.

Si la API usa otra URL, crea `frontend/.env`:

```bash
VITE_API_URL=http://localhost:8010
```

En este proyecto el frontend usa `http://localhost:8010` por defecto porque los puertos `8000` y `8001` pueden estar ocupados por otros servicios locales.

## Pruebas sugeridas

Politicas con RAG:

```text
Cual es la politica de devoluciones?
Cuanto tarda el envio express?
Que pasa si un pedido llega con retraso?
```

Tools:

```text
Busca el pedido PED-1234
Calcula un reembolso del 20% sobre 89.99
Quiero escalar este caso por cobro duplicado
```

Memoria:

```text
Busca el pedido PED-1234
Y cual era su total?
```

Sesiones separadas:

1. Usa `session_id=cliente-a` y pregunta por un pedido.
2. Usa `session_id=cliente-b` y pregunta `cual era su total?`.
3. El asistente no deberia conocer el pedido de `cliente-a`.

## Notas

- `casos_escalados.json` se crea automaticamente cuando se usa la tool de escalado.
- `DELETE /chat/{session_id}` limpia memoria con el almacenamiento interno de `MemorySaver` cuando la version instalada de LangGraph lo expone.
- Si cambias el modelo de Groq, actualiza `GROQ_MODEL` en `.env`.
- Para produccion conviene sustituir `MemorySaver` por un checkpointer persistente, por ejemplo Postgres.

## Checklist del lab

- [x] La base de conocimiento tiene al menos 10 politicas.
- [x] El agente usa RAG para responder preguntas sobre politicas.
- [x] El agente usa tools para pedidos y reembolsos.
- [x] La memoria mantiene contexto entre turnos de la misma sesion.
- [x] `POST /chat` implementado.
- [x] Dos sesiones distintas no comparten historial si usan `session_id` diferente.
- [x] Bonus: tool `escalar_a_humano`.
- [x] Bonus: endpoint `GET /chat/{session_id}/historial`.
- [x] Bonus extra: frontend en Vue.
