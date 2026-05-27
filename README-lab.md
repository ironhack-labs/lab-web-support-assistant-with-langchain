# 🤖 Lab — Asistente de Soporte con LangChain Completo

## Estructura del proyecto
```
lab-web-support-assistant-with-langchain/
├── .env                    # OPENAI_API_KEY=sk-...
├── requirements.txt
├── politicas.txt           # Base de conocimiento (10+ políticas)
├── ingestar.py             # Paso 1: indexar politicas.txt en ChromaDB
├── tools.py                # Paso 2: definición de todas las tools
├── agente.py               # Paso 3: grafo LangGraph con RAG + memoria
├── main.py                 # Paso 4: API FastAPI
├── chroma_db/              # Generado al ejecutar ingestar.py
└── casos_escalados.json    # Generado cuando se usa escalar_a_humano (BONUS)
```

## Cómo ejecutar (orden estricto)

```bash
# 1. Activar entorno
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Asegurarse de tener .env con la API key
echo "OPENAI_API_KEY=sk-tu-clave-aqui" > .env

# 3. Indexar la base de conocimiento (solo hay que hacerlo UNA VEZ)
python ingestar.py

# 4. Arrancar la API
uvicorn main:app --reload --port 8000

# 5. Abrir Swagger UI en el navegador
# http://localhost:8000/docs
```

## Probar los endpoints con curl

```bash
# Chat básico
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user-001", "mensaje": "¿Cuántos días tengo para devolver un producto?"}'

# Consultar pedido (activa la tool buscar_pedido)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user-001", "mensaje": "¿Cuál es el estado del pedido PED-1234?"}'

# Contexto entre turnos (misma sesión, sin repetir el pedido)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user-001", "mensaje": "¿Y cuánto sería el reembolso al 50%?"}'

# Ver historial de la sesión (BONUS)
curl http://localhost:8000/chat/user-001/historial

# Sesión diferente — historial independiente
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user-999", "mensaje": "¿Qué pasó con el pedido PED-1234?"}'
```

## Checklist del Lab ✅

- [x] Base de conocimiento con 10+ políticas indexadas en ChromaDB
- [x] Agente usa RAG para responder sobre políticas
- [x] Tools: buscar_pedido y calcular_reembolso
- [x] Memoria conversacional por session_id
- [x] POST /chat funciona correctamente
- [x] Dos sesiones distintas no comparten historial

## BONUS completados ✅

- [x] Tool `escalar_a_humano` — registra casos en `casos_escalados.json`
- [x] GET `/chat/{session_id}/historial` — devuelve historial completo
- [ ] PostgresSaver — requiere PostgreSQL en producción

## Conceptos clave aprendidos

| Concepto | Archivo | Línea |
|---|---|---|
| RAG chunking + overlap | ingestar.py | splitter |
| @tool docstring como contrato | tools.py | cada @tool |
| operator.add como reducer | agente.py | EstadoSoporte |
| Edge condicional tool_calls | agente.py | debe_continuar |
| MemorySaver + thread_id | agente.py | checkpointer |
| get_state() para historial | main.py | /historial |