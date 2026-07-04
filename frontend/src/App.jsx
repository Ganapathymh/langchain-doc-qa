import { useState } from 'react'
import PDFUpload from './components/PDFUpload'
import ChatBox from './components/ChatBox'
import './App.css'

const API = 'http://localhost:8000'

export default function App() {
  // session is null until a PDF is uploaded.
  // Once uploaded: { session_id, filename, chunks, pages, characters }
  const [session, setSession] = useState(null)

  return (
    <div className="app">

      {/* ── Top navigation bar ── */}
      <nav className="navbar">
        <span className="logo">🦜 LangChain Doc Q&amp;A</span>

        {session && (
          <span className="nav-info">
            {session.filename} &nbsp;·&nbsp;
            {session.chunks} chunks &nbsp;·&nbsp;
            {session.pages} pages &nbsp;·&nbsp;
            {session.edges} graph edges
          </span>
        )}

        {session && (
          <button className="btn-new" onClick={() => setSession(null)}>
            + New PDF
          </button>
        )}
      </nav>

      {/* ── Page content ── */}
      <main className="main">
        {!session
          ? <PDFUpload api={API} onSuccess={setSession} />
          : <ChatBox   api={API} session={session} />
        }
      </main>

    </div>
  )
}
