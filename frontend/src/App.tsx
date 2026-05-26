import { useRef, useState } from "react";
import type { ChatRequest, ChatResponse, Message } from "./types";

const SESSION_ID = crypto.randomUUID();
const API = "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  async function sendMessage() {
    const text = input.trim();
    if (!text || loading) return;

    const userMsg: Message = { role: "user", content: text };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const body: ChatRequest = { session_id: SESSION_ID, mensaje: text };
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      if (!res.ok) throw new Error(`Error ${res.status}`);

      const data: ChatResponse = await res.json();
      const assistantMsg: Message = {
        role: "assistant",
        content: data.respuesta,
        toolUsed: data.tool_usado,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Error: ${String(err)}` },
      ]);
    } finally {
      setLoading(false);
      setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
    }
  }

  function handleKey(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter") sendMessage();
  }

  async function clearSession() {
    await fetch(`${API}/chat/${SESSION_ID}`, { method: "DELETE" });
    setMessages([]);
  }

  return (
    <div style={styles.container}>
      <header style={styles.header}>
        <span>Support Assistant 🛒</span>
        <button style={styles.clearBtn} onClick={clearSession}>
          New session
        </button>
      </header>

      <div style={styles.messages}>
        {messages.length === 0 && (
          <p style={styles.hint}>
            Ask about your order, returns, warranty, or store policies.
          </p>
        )}
        {messages.map((msg, i) => (
          <div key={i} style={msg.role === "user" ? styles.userBubble : styles.botBubble}>
            <span>{msg.content}</span>
            {msg.toolUsed && <span style={styles.badge}>🔧 tool</span>}
          </div>
        ))}
        {loading && <div style={styles.botBubble}>...</div>}
        <div ref={bottomRef} />
      </div>

      <div style={styles.inputRow}>
        <input
          style={styles.input}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKey}
          placeholder="Type your message..."
          disabled={loading}
        />
        <button style={styles.sendBtn} onClick={sendMessage} disabled={loading}>
          Send
        </button>
      </div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: "flex",
    flexDirection: "column",
    height: "100vh",
    maxWidth: 640,
    margin: "0 auto",
    fontFamily: "system-ui, sans-serif",
  },
  header: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "12px 16px",
    background: "#1e293b",
    color: "#fff",
    fontSize: 18,
    fontWeight: 600,
  },
  clearBtn: {
    background: "transparent",
    border: "1px solid #94a3b8",
    color: "#94a3b8",
    borderRadius: 6,
    padding: "4px 10px",
    cursor: "pointer",
    fontSize: 13,
  },
  messages: {
    flex: 1,
    overflowY: "auto",
    padding: 16,
    display: "flex",
    flexDirection: "column",
    gap: 10,
    background: "#f1f5f9",
  },
  hint: { color: "#94a3b8", textAlign: "center", marginTop: 40, fontSize: 14 },
  userBubble: {
    alignSelf: "flex-end",
    background: "#2563eb",
    color: "#fff",
    borderRadius: "12px 12px 2px 12px",
    padding: "8px 14px",
    maxWidth: "75%",
  },
  botBubble: {
    alignSelf: "flex-start",
    background: "#fff",
    color: "#1e293b",
    borderRadius: "12px 12px 12px 2px",
    padding: "8px 14px",
    maxWidth: "75%",
    boxShadow: "0 1px 3px rgba(0,0,0,0.08)",
    display: "flex",
    gap: 8,
    alignItems: "center",
  },
  badge: { fontSize: 11, color: "#64748b" },
  inputRow: {
    display: "flex",
    gap: 8,
    padding: "12px 16px",
    background: "#fff",
    borderTop: "1px solid #e2e8f0",
  },
  input: {
    flex: 1,
    padding: "8px 12px",
    border: "1px solid #cbd5e1",
    borderRadius: 8,
    fontSize: 15,
    outline: "none",
  },
  sendBtn: {
    background: "#2563eb",
    color: "#fff",
    border: "none",
    borderRadius: 8,
    padding: "8px 18px",
    cursor: "pointer",
    fontSize: 15,
    fontWeight: 600,
  },
};
