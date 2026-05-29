import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from langchain_core.messages import AIMessage

# Importamos la app de FastAPI
from main import app

# Cliente de pruebas de FastAPI
client = TestClient(app)

@pytest.fixture
def mock_agente():
    """
    Fixture de pytest que simula (mockea) el comportamiento del agente de LangGraph.
    Esto evita que los tests hagan llamadas reales a la API de OpenAI y nos ahorra dinero/tiempo,
    además de no requerir que ChromaDB esté instanciado.
    """
    with patch("main.agente.invoke") as mock_invoke:
        # Simulamos la respuesta que daría LangGraph
        mock_invoke.return_value = {
            "mensajes": [
                AIMessage(content="Esta es una respuesta simulada por el mock para el test de pytest.")
            ]
        }
        yield mock_invoke

def test_endpoint_chat(mock_agente):
    """Prueba que el endpoint POST /chat funciona correctamente."""
    payload = {
        "session_id": "sesion_test_123",
        "mensaje": "¿Cuál es la política de devoluciones?"
    }
    
    response = client.post("/chat", json=payload)
    
    # Verificar estado HTTP
    assert response.status_code == 200
    
    # Verificar la respuesta JSON
    data = response.json()
    assert "respuesta" in data
    assert data["respuesta"] == "Esta es una respuesta simulada por el mock para el test de pytest."
    
    # Verificar que el agente fue llamado con los parámetros correctos
    mock_agente.assert_called_once()
    
    # Inspeccionamos los argumentos con los que se llamó a nuestro mock
    args, kwargs = mock_agente.call_args
    assert "config" in kwargs
    assert kwargs["config"]["configurable"]["thread_id"] == "sesion_test_123"

def test_endpoint_limpiar_sesion():
    """Prueba el endpoint DELETE /chat/{session_id}."""
    response = client.delete("/chat/sesion_test_123")
    
    assert response.status_code == 200
    data = response.json()
    assert "mensaje" in data
    assert "cerrada" in data["mensaje"]
    assert "sesion_test_123" in data["mensaje"]
