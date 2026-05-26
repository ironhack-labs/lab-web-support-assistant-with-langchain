export interface Message {
  role: "user" | "assistant";
  content: string;
  toolUsed?: boolean;
}

export interface ChatRequest {
  session_id: string;
  mensaje: string;
}

export interface ChatResponse {
  respuesta: string;
  tool_usado: boolean;
}
