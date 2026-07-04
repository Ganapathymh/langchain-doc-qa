import { useState, useRef, useEffect } from 'react'

export default function ChatBox({ api, session }) {
  const [messages, setMessages] = useState([
    {
      role: 'bot',
      text: `Hi! I've read "${session.filename}" (${session.chunks} chunks · ${session.pages} pages · ${session.edges} graph edges). What would you like to know?\n\nI remember our full conversation, so feel free to ask follow-up questions.`,
    },
  ])
  const [input,   setInput]   = useState('')
  const [loading, setLoading] = useState(false)
  const bottomRef             = useRef()

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const send = async () => {
    const q = input.trim()
    if (!q || loading) return

    setInput('')
    setMessages(prev => [...prev, { role: 'user', text: q }])
    setLoading(true)

    try {
      const res  = await fetch(`${api}/ask`, {
        method : 'POST',
        headers: { 'Content-Type': 'application/json' },
        body   : JSON.stringify({ session_id: session.session_id, question: q }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Something went wrong.')

      setMessages(prev => [...prev, {
        role: 'bot',
        text: data.answer,
        // sources_used comes from LangChain's ConversationalRetrievalChain
        // — it's the number of Document chunks the retriever returned
        meta: `🦜 LangChain+Graph · 📚 ${data.seed_chunks} vector + 🕸️ ${data.graph_chunks} graph = ${data.sources_used} chunks`,
      }])
    } catch (e) {
      setMessages(prev => [...prev, { role: 'bot', text: `Error: ${e.message}`, isError: true }])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="chatbox">
      <div className="messages">
        {messages.map((m, i) => (
          <div key={i} className={`message ${m.role} ${m.isError ? 'error' : ''}`}>
            <div className="bubble">{m.text}</div>
            {m.meta && <div className="meta">{m.meta}</div>}
          </div>
        ))}

        {loading && (
          <div className="message bot">
            <div className="bubble thinking">
              <span /><span /><span />
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      <div className="input-bar">
        <input
          className="chat-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && send()}
          placeholder="Ask a question about your PDF…"
          disabled={loading}
          autoFocus
        />
        <button
          className="send-btn"
          onClick={send}
          disabled={loading || !input.trim()}
        >
          Send
        </button>
      </div>
    </div>
  )
}
