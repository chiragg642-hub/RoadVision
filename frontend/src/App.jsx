import { useEffect, useRef, useState } from 'react'
import { Activity, ArrowDownToLine, ArrowUpRight, BadgeCheck, Camera, Check, ChevronDown, CircleHelp, Clock3, CloudUpload, FileVideo2, Image as ImageIcon, LoaderCircle, MapPin, Play, Radar, ScanLine, Settings2, ShieldAlert, Sparkles, Upload, Video, X } from 'lucide-react'

const API = import.meta.env.VITE_API_URL || ''
const pretty = (n) => n < 1024 * 1024 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`
const time = (s) => `${Math.floor(s / 60).toString().padStart(2, '0')}:${Math.floor(s % 60).toString().padStart(2, '0')}`

export default function App() {
  const input = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [drag, setDrag] = useState(false)
  const [threshold, setThreshold] = useState(35)
  const [health, setHealth] = useState('checking')
  const [tab, setTab] = useState('All detections')

  useEffect(() => { fetch(`${API}/api/health`).then(r => r.ok ? r.json() : Promise.reject()).then(d => setHealth(d.model_ready ? 'ready' : 'setup')).catch(() => setHealth('offline')) }, [])
  useEffect(() => { if (!file) return; const url = URL.createObjectURL(file); setPreview(url); return () => URL.revokeObjectURL(url) }, [file])
  const selectFile = (f) => { if (!f) return; setFile(f); setResult(null); setError('') }
  const analyze = async () => {
    if (!file) return
    setBusy(true); setError(''); setResult(null)
    const body = new FormData(); body.append('file', file); body.append('conf', String(threshold / 100))
    try { const res = await fetch(`${API}/api/analyze`, { method: 'POST', body }); const data = await res.json(); if (!res.ok) throw new Error(data.detail || 'Analysis failed. Check that the API and model weights are available.'); setResult(data) }
    catch (e) { setError(e.message || 'Could not connect to the RoadVision API.') }
    finally { setBusy(false) }
  }
  const detections = result?.detections || []
  const visible = tab === 'All detections' ? detections : detections.filter(d => d.class_name.toLowerCase().includes(tab.toLowerCase().replace('s', '')))
  const outputUrl = result?.output_url ? `${API}${result.output_url}` : ''
  const isVideo = file?.type.startsWith('video/')

  return <div className="app-shell">
    <aside className="sidebar">
      <a className="brand" href="#"><span className="brand-mark"><Radar size={22}/></span><span>road<span className="brand-light">vision</span><small>FIELD INTELLIGENCE</small></span></a>
      <div className="side-label">WORKSPACE</div>
      <button className="nav-item active"><ScanLine size={17}/>Inspection studio</button>
      <button className="nav-item muted" onClick={() => input.current?.click()}><Clock3 size={17}/>Recent inspections</button>
      <div className="side-label project-label">PROJECT</div>
      <div className="project-card"><span className="project-dot"/><div><b>Highway survey</b><small>Road condition review</small></div><ChevronDown size={15}/></div>
      <div className="side-spacer"/>
      <div className="model-card"><div className="model-top"><span className="model-icon"><Sparkles size={15}/></span><span>ACTIVE MODEL</span><span className={`status-dot ${health === 'ready' ? 'good' : ''}`}/></div><b>YOLO11n · RDD2022</b><small>{health === 'ready' ? 'Model connected' : health === 'offline' ? 'API unavailable' : health === 'setup' ? 'Weights not configured' : 'Connecting to model…'}</small></div>
      <button className="nav-item muted settings"><Settings2 size={17}/>Settings</button>
      <div className="profile"><div className="avatar">RV</div><div><b>RoadVision project</b><small>Demo workspace</small></div><ChevronDown size={15}/></div>
    </aside>
    <main className="main-content">
      <header className="topbar"><div className="breadcrumbs">RoadVision <span>/</span> <b>Inspection studio</b></div><div className="top-actions"><span className="secure"><ShieldAlert size={14}/> Human review recommended</span><button className="help"><CircleHelp size={17}/><span>Help</span></button></div></header>
      <div className="content-wrap">
        <section className="page-heading"><div><div className="eyebrow"><span/> ROAD CONDITION ANALYSIS</div><h1>Inspection studio</h1><p>Turn road footage into a reviewable defect report.</p></div><button className="text-button" onClick={() => { setFile(null); setResult(null); setError('') }}><span>＋</span> New inspection</button></section>
        <section className="workspace-grid">
          <div className="left-column">
            <div className="panel upload-panel">
              <div className="panel-heading"><div><span className="step">01</span><div><h2>Source footage</h2><p>Upload a road video or photo to begin</p></div></div><button className="icon-button" title="Supported formats: MP4, MOV, JPG, PNG"><CircleHelp size={17}/></button></div>
              {!file ? <div className={`dropzone ${drag ? 'dragging' : ''}`} onClick={() => input.current?.click()} onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); selectFile(e.dataTransfer.files[0]) }}>
                <input ref={input} type="file" accept="video/mp4,video/quicktime,video/webm,image/jpeg,image/png,image/webp" hidden onChange={e => selectFile(e.target.files[0])}/>
                <div className="upload-icon"><CloudUpload size={23}/></div><b>Drop your road footage here</b><span>or <em>browse files</em> from your device</span><small>MP4, MOV, WEBM, JPG or PNG <i>·</i> Up to 500 MB</small>
              </div> : <div className="file-card"><div className="file-preview">{isVideo ? <video src={preview} muted /> : <img src={preview} alt="Selected road footage"/>}<span className="preview-type">{isVideo ? <Video size={13}/> : <ImageIcon size={13}/>}</span></div><div className="file-info"><b>{file.name}</b><span>{pretty(file.size)} <i>·</i> {isVideo ? 'Video footage' : 'Road photo'}</span></div><button className="remove-file" onClick={() => { setFile(null); setResult(null) }} aria-label="Remove file"><X size={17}/></button></div>}
              <div className="upload-footer"><div className="privacy-note"><BadgeCheck size={15}/>Files are processed for this inspection</div><span className="supported"><Camera size={14}/> Images &amp; video</span></div>
            </div>
            <div className="panel settings-panel"><div className="panel-heading compact"><div><span className="step">02</span><div><h2>Detection settings</h2><p>Adjust what the model reports</p></div></div><Settings2 size={17} className="heading-icon"/></div><div className="setting-row"><div><b>Confidence threshold</b><span>Detections below this score are hidden</span></div><div className="range-value">{threshold}%</div></div><input className="range" type="range" min="10" max="80" value={threshold} onChange={e => setThreshold(Number(e.target.value))}/><div className="range-labels"><span>More detections</span><span>Higher confidence</span></div><div className="classes-row"><span>CLASSES INCLUDED</span><div className="chips"><span><i/>Cracks</span><span><i/>Potholes</span></div></div></div>
            <button className="analyze-button" disabled={!file || busy} onClick={analyze}>{busy ? <><LoaderCircle className="spin" size={17}/> Analyzing footage…</> : <><ScanLine size={17}/> Analyze footage <ArrowUpRight size={16}/></>}</button>
            {error && <div className="error-box"><ShieldAlert size={16}/><span>{error}</span></div>}
          </div>
          <div className="right-column">
            <div className="panel results-panel"><div className="panel-heading results-heading"><div><span className="step">03</span><div><h2>Inspection results</h2><p>{result ? 'Analysis complete · review before exporting' : 'Detections will appear here after analysis'}</p></div></div>{result && <button className="export-button" onClick={() => window.open(`${API}/api/export/${result.inspection_id}`, '_blank')}><ArrowDownToLine size={15}/> Export report</button>}</div>
              {!result ? <div className="empty-results"><div className="empty-art"><div className="art-road"><span/><span/><span/></div><div className="scan-line"/></div><b>Your road review starts here</b><p>Upload footage and run an inspection to see<br/>detected defects, timestamps, and confidence.</p><div className="empty-stats"><span><i/>Defect locations</span><span><i/>Frame timestamps</span><span><i/>Exportable report</span></div></div> : <><div className="summary-strip"><div><small>DEFECTS FOUND</small><b>{detections.length}<span> detections</span></b></div><div><small>FRAMES REVIEWED</small><b>{result.frames_processed || 1}<span> frames</span></b></div><div><small>PROCESSING TIME</small><b>{result.processing_seconds?.toFixed(1) || '—'}<span> sec</span></b></div></div><div className="media-output">{outputUrl && (isVideo ? <video controls src={outputUrl}/> : <img src={outputUrl} alt="Annotated inspection result"/>)}{!outputUrl && <div className="no-preview">Annotated output unavailable</div>}</div><div className="detection-toolbar"><div className="tabs"><button className={tab === 'All detections' ? 'selected' : ''} onClick={() => setTab('All detections')}>All <span>{detections.length}</span></button><button className={tab === 'Cracks' ? 'selected' : ''} onClick={() => setTab('Cracks')}>Cracks</button><button className={tab === 'Potholes' ? 'selected' : ''} onClick={() => setTab('Potholes')}>Potholes</button></div><span className="sort-label">Highest confidence <ChevronDown size={13}/></span></div><div className="detection-list">{visible.length ? visible.slice(0, 50).map((d, i) => <div className="detection-row" key={`${d.frame}-${d.class_name}-${i}`}><div className={`defect-icon ${d.class_name.includes('pothole') ? 'pothole' : ''}`}>{d.class_name.includes('pothole') ? <MapPin size={15}/> : <Activity size={15}/>}</div><div className="defect-main"><b>{d.class_name.replaceAll('_', ' ')}</b><span>{d.timestamp || 'Still image'}{d.frame != null ? ` · Frame ${d.frame}` : ''}</span></div><div className="confidence"><span>{Math.round(d.confidence * 100)}%</span><i><b style={{ width: `${d.confidence * 100}%` }}/></i></div><button className="jump-button" title="Jump to detection"><Play size={12}/></button></div>) : <div className="no-detections">No detections in this category.</div>}{detections.length > 50 && <div className="more-rows">Showing first 50 of {detections.length} detections</div>}</div></>}
            </div>
            <div className="tip-card"><div className="tip-icon"><Sparkles size={16}/></div><div><b>Built for faster field reviews</b><p>RoadVision highlights likely defects so your team can focus attention where it matters. Always verify findings before making decisions.</p></div></div>
          </div>
        </section>
        <footer className="page-footer"><span>ROADVISION <i>·</i> PROJECT DEMO</span><span>AI-assisted review <i>·</i> Human verification recommended</span></footer>
      </div>
    </main>
  </div>
}
