<script setup>
import { Calculator, FileClock, LifeBuoy, PackageSearch, RefreshCw, RotateCcw, Send } from '@lucide/vue'
import { computed, nextTick, ref } from 'vue'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8010'

const sessionId = ref(`demo-${crypto.randomUUID().slice(0, 8)}`)
const draft = ref('')
const loading = ref(false)
const error = ref('')
const messages = ref([
  {
    role: 'assistant',
    content: 'Hola. Puedo ayudarte con politicas, pedidos, reembolsos o escalar un caso.',
  },
])
const chatLog = ref(null)

const canSend = computed(() => draft.value.trim().length > 0 && !loading.value)

async function scrollToBottom() {
  await nextTick()
  chatLog.value?.scrollTo({ top: chatLog.value.scrollHeight, behavior: 'smooth' })
}

async function sendMessage() {
  if (!canSend.value) return

  const text = draft.value.trim()
  draft.value = ''
  error.value = ''
  messages.value.push({ role: 'user', content: text })
  loading.value = true
  await scrollToBottom()

  try {
    const response = await fetch(`${API_URL}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId.value, mensaje: text }),
    })

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`)
    }

    const data = await response.json()
    messages.value.push({ role: 'assistant', content: data.respuesta || 'Sin respuesta.' })
  } catch (err) {
    error.value = 'No se pudo conectar con la API. Revisa que FastAPI este activo en el puerto 8010.'
  } finally {
    loading.value = false
    await scrollToBottom()
  }
}

async function loadHistory() {
  error.value = ''
  try {
    const response = await fetch(`${API_URL}/chat/${encodeURIComponent(sessionId.value)}/historial`)
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const data = await response.json()
    const visible = data.mensajes.filter((message) => message.role === 'user' || message.role === 'assistant')
    messages.value = visible.length ? visible : messages.value
  } catch (err) {
    error.value = 'No se pudo cargar el historial de la sesion.'
  }
}

async function resetSession() {
  await fetch(`${API_URL}/chat/${encodeURIComponent(sessionId.value)}`, { method: 'DELETE' }).catch(() => {})
  sessionId.value = `demo-${crypto.randomUUID().slice(0, 8)}`
  messages.value = [
    {
      role: 'assistant',
      content: 'Sesion nueva. Puedo ayudarte con politicas, pedidos, reembolsos o escalar un caso.',
    },
  ]
  error.value = ''
  draft.value = ''
}

function useExample(text) {
  draft.value = text
}
</script>

<template>
  <main class="app-shell">
    <aside class="sidebar">
      <div>
        <p class="eyebrow">Lab LangChain</p>
        <h1>Soporte al cliente</h1>
      </div>

      <label class="field">
        <span>Sesion</span>
        <input v-model="sessionId" type="text" autocomplete="off" />
      </label>

      <div class="actions">
        <button type="button" @click="loadHistory">
          <FileClock :size="18" aria-hidden="true" />
          Historial
        </button>
        <button type="button" class="secondary" @click="resetSession">
          <RefreshCw :size="18" aria-hidden="true" />
          Nueva sesion
        </button>
      </div>

      <div class="examples">
        <button type="button" @click="useExample('Cual es la politica de devoluciones?')">
          <RotateCcw :size="17" aria-hidden="true" />
          Devoluciones
        </button>
        <button type="button" @click="useExample('Busca el pedido PED-1234')">
          <PackageSearch :size="17" aria-hidden="true" />
          Pedido
        </button>
        <button type="button" @click="useExample('Calcula un reembolso del 20% sobre 89.99')">
          <Calculator :size="17" aria-hidden="true" />
          Reembolso
        </button>
        <button type="button" @click="useExample('Quiero escalar este caso por cobro duplicado')">
          <LifeBuoy :size="17" aria-hidden="true" />
          Escalar
        </button>
      </div>
    </aside>

    <section class="chat-panel" aria-label="Chat de soporte">
      <div ref="chatLog" class="chat-log">
        <article
          v-for="(message, index) in messages"
          :key="index"
          class="message"
          :class="message.role"
        >
          <span>{{ message.role === 'user' ? 'Cliente' : 'Asistente' }}</span>
          <p>{{ message.content }}</p>
        </article>
        <article v-if="loading" class="message assistant">
          <span>Asistente</span>
          <p>Consultando...</p>
        </article>
      </div>

      <p v-if="error" class="error">{{ error }}</p>

      <form class="composer" @submit.prevent="sendMessage">
        <textarea
          v-model="draft"
          rows="2"
          placeholder="Escribe tu consulta..."
          @keydown.enter.exact.prevent="sendMessage"
        />
        <button type="submit" :disabled="!canSend">
          <Send :size="18" aria-hidden="true" />
          Enviar
        </button>
      </form>
    </section>
  </main>
</template>
