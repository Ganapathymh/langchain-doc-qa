import { useState, useRef } from 'react'

export default function PDFUpload({ api, onSuccess }) {
  const [dragging, setDragging] = useState(false)
  const [status,   setStatus]   = useState('idle')   // idle | uploading | error
  const [error,    setError]    = useState('')
  const inputRef                = useRef()

  const upload = async (file) => {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setError('Please select a PDF file.')
      setStatus('error')
      return
    }

    setStatus('uploading')
    setError('')

    const form = new FormData()
    form.append('file', file)

    try {
      const res  = await fetch(`${api}/upload`, { method: 'POST', body: form })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Upload failed')
      onSuccess(data)
    } catch (e) {
      setError(e.message)
      setStatus('error')
    }
  }

  const onDragOver  = (e) => { e.preventDefault(); setDragging(true) }
  const onDragLeave = ()  => setDragging(false)
  const onDrop      = (e) => { e.preventDefault(); setDragging(false); upload(e.dataTransfer.files[0]) }

  return (
    <div className="upload-screen">
      <p className="upload-title">Upload your PDF</p>
      <p className="upload-subtitle">LangChain will read, chunk, embed and index it</p>

      <div
        className={`drop-zone ${dragging ? 'dragging' : ''}`}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
        onClick={() => status !== 'uploading' && inputRef.current.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf"
          style={{ display: 'none' }}
          onChange={(e) => upload(e.target.files[0])}
        />

        {status === 'uploading' ? (
          <>
            <div className="spinner" />
            <p className="processing-text">Processing your PDF…</p>
            <p className="processing-sub">Loading → Splitting → Embedding → Indexing</p>
          </>
        ) : (
          <>
            <div className="upload-icon">📄</div>
            <p className="upload-label">Drag &amp; drop your PDF here</p>
            <p className="upload-hint">or click to browse</p>
          </>
        )}
      </div>

      {status === 'error' && (
        <p className="error-pill">⚠️ {error}</p>
      )}
    </div>
  )
}
