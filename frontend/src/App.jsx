import { useEffect, useRef, useState } from 'react'
import { Activity, ArrowDownToLine, ArrowUpRight, BadgeCheck, Camera, Check, ChevronDown, CircleHelp, Clock3, CloudUpload, FileVideo2, Image as ImageIcon, LoaderCircle, MapPin, Radar, ScanLine, Settings2, ShieldAlert, Sparkles, Upload, Video, X } from 'lucide-react'

const API = import.meta.env.VITE_API_URL || ''
const pretty = (n) => n < 1024 * 1024 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`
const time = (s) => `${Math.floor(s / 60).toString().padStart(2, '0')}:${Math.floor(s % 60).toString().padStart(2, '0')}`

export default function App() {
  const input = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState(null)
  const [error, setError] = useState('')
  const [drag, setDrag] = useState(false)
  const [threshold, setThreshold] = useState(35)
  const [health, setHealth] = useState('checking')
  const [tab, setTab] = useState('All detections')
  const [sort, setSort] = useState('confidence')
  const [shownCount, setShownCount] = useState(100)
  const videoRef = useRef(null)

  useEffect(() => { fetch(`${API}/api/health`).then(r => r.ok ? r.json() : Promise.reject()).then(d => setHealth(d.model_ready ? 'ready' : 'setup')).catch(() => setHealth('offline')) }, [])
  useEffect(() => { if (!file) return; const url = URL.createObjectURL(file); setPreview(url); return () => URL.revokeObjectURL(url) }, [file])
  const selectFile = (f) => { if (!f) return; setFile(f); setResult(null); setError('') }
  const analyze = async () => {
    if (!file) return
    setBusy(true); setError(''); setResult(null)
    const inspectionId = crypto.randomUUID().replaceAll('-', '')
    const body = new FormData(); body.append('file', file); body.append('conf', String(threshold / 100)); body.append('inspection_id', inspectionId)
    setProgress({ stage: 'uploading', percent: null })
    const progressController = new AbortController()
    const progressPolling = (async () => {
      try {
        while (!progressController.signal.aborted) {
          const response = await fetch(`${API}/api/progress/${inspectionId}`, { signal: progressController.signal })
          if (response.ok) {
            const data = await response.json()
            setProgress(data)
            if (data.stage === 'complete' || data.stage === 'failed') return
          } else if (response.status !== 404) {
            throw new Error(`Progress request failed (${response.status}).`)
          }
          await new Promise(resolve => setTimeout(resolve, 400))
        }
      } catch (e) {
        if (e.name === 'AbortError') return
        console.error('Could not read inspection progress.', e)
        setProgress({ stage: 'unavailable', percent: null })
      }
    })()
    try { const res = await fetch(`${API}/api/analyze`, { method: 'POST', body }); const data = await res.json(); if (!res.ok) throw new Error(data.detail || 'Analysis failed. Check that the API and model weights are available.'); setResult(data) }
    catch (e) { setError(e.message || 'Could not connect to the RoadVision API.') }
    finally { progressController.abort(); await progressPolling; setBusy(false); setProgress(null) }
  }
  const detections = result?.detections || []
  const visible = detections.filter(d => {
    const name = d.class_name.toLowerCase().replaceAll('_', ' ')
    if (tab === 'All detections') return true
    if (tab === 'Cracks') return name.includes('crack')
    if (tab === 'Potholes') return name.includes('pothole')
    return name.includes(tab.toLowerCase())
  }).slice().sort((a, b) => sort === 'time' ? (a.frame ?? 0) - (b.frame ?? 0) : sort === 'class' ? a.class_name.localeCompare(b.class_name) : b.confidence - a.confidence)
  const visibleRows = visible.slice(0, shownCount)
  const jumpTo = (d) => {
    if (!videoRef.current || d.frame == null) return
    videoRef.current.pause()
    videoRef.current.currentTime = Number(d.timestamp?.split(':').reduce((a, n) => a * 60 + Number(n), 0)) || 0
  }
  const outputUrl = result?.output_url ? `${API}${result.output_url}` : ''
  const isVideo = file?.type.startsWith('video/')
  const progressLabels = {
    uploading: 'Uploading footage',
    preparing: 'Preparing inspection',
    loading_model: 'Loading detection model',
    processing: isVideo ? 'Processing video' : 'Processing image',
    finalizing: 'Finalizing results',
    complete: 'Analysis complete',
    failed: 'Analysis failed',
    unavailable: 'Live progress unavailable',
  }
  const progressLabel = progress && (progressLabels[progress.stage] || 'Preparing inspection')
  const hasProgressPercent = Number.isFinite(progress?.percent)
  const progressDetails = progress?.stage === 'processing'
    ? progress.total_frames
      ? `${progress.processed_frames} of ${progress.total_frames} frames`
      : `${progress.processed_frames || 0} frames processed`
    : progress?.stage === 'uploading'
      ? 'Uploading your source footage…'
      : progress?.stage === 'loading_model'
        ? 'Starting the detection model…'
        : progress?.stage === 'finalizing'
          ? 'Preparing the annotated output and report…'
          : progress?.stage === 'unavailable'
            ? 'Analysis continues, but live progress could not be loaded.'
            : 'This may take a little while.'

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
            {busy && progress && <div className="progress-card" role="status" aria-live="polite">
              <div className="progress-heading"><b>{progressLabel}</b>{hasProgressPercent && <span>{progress.percent}%</span>}</div>
              <div className={`progress-track ${hasProgressPercent ? '' : 'indeterminate'}`} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={hasProgressPercent ? progress.percent : undefined} aria-valuetext={hasProgressPercent ? `${progress.percent}%` : progressLabel}>
                <span className="progress-fill" style={hasProgressPercent ? { width: `${progress.percent}%` } : undefined}/>
              </div>
              <small>{progressDetails}</small>
            </div>}
            {error && <div className="error-box"><ShieldAlert size={16}/><span>{error}</span></div>}
          </div>
          <div className="right-column">
            <div className="panel results-panel"><div className="panel-heading results-heading"><div><span className="step">03</span><div><h2>Inspection results</h2><p>{result ? 'Analysis complete · review before exporting' : 'Detections will appear here after analysis'}</p></div></div>{result && <button className="export-button" onClick={() => window.open(`${API}/api/export/${result.inspection_id}`, '_blank')}><ArrowDownToLine size={15}/> Export report</button>}</div>
              {!result ? <div className="empty-results"><div className="empty-art"><div className="art-road"><span/><span/><span/></div><div className="scan-line"/></div><b>Your road review starts here</b><p>Upload footage and run an inspection to see<br/>detected defects, timestamps, and confidence.</p><div className="empty-stats"><span><i/>Defect locations</span><span><i/>Frame timestamps</span><span><i/>Exportable report</span></div></div> : <><div className="summary-strip"><div><small>DEFECTS FOUND</small><b>{detections.length}<span> detections</span></b></div><div><small>FRAMES REVIEWED</small><b>{result.frames_processed || 1}<span> frames</span></b></div><div><small>PROCESSING TIME</small><b>{result.processing_seconds?.toFixed(1) || '—'}<span> sec</span></b></div></div><div className="media-output">{outputUrl && (isVideo ? <video ref={videoRef} controls preload="metadata" src={outputUrl}/> : <img src={outputUrl} alt="Annotated inspection result"/>)}{!outputUrl && <div className="no-preview">Annotated output unavailable</div>}</div><div className="detection-toolbar"><div className="tabs"><button className={tab === 'All detections' ? 'selected' : ''} onClick={() => {setTab('All detections');setShownCount(100)}}>All <span>{detections.length}</span></button><button className={tab === 'Cracks' ? 'selected' : ''} onClick={() => {setTab('Cracks');setShownCount(100)}}>Cracks <span>{detections.filter(d => d.class_name.toLowerCase().includes('crack')).length}</span></button><button className={tab === 'Potholes' ? 'selected' : ''} onClick={() => {setTab('Potholes');setShownCount(100)}}>Potholes <span>{detections.filter(d => d.class_name.toLowerCase().includes('pothole')).length}</span></button></div><label className="sort-control"><span className="sr-only">Sort detections</span><select value={sort} onChange={e => setSort(e.target.value)}><option value="confidence">Highest confidence</option><option value="time">Earliest timestamp</option><option value="class">Class name</option></select><ChevronDown size={13}/></label></div><div className="detection-list">{visibleRows.length ? visibleRows.map((d, i) => <div className="detection-row" key={`${d.frame}-${d.class_name}-${i}`}><div className={`defect-icon ${d.class_name.toLowerCase().includes('pothole') ? 'pothole' : ''}`}>{d.class_name.toLowerCase().includes('pothole') ? <MapPin size={15}/> : <Activity size={15}/>}</div><div className="defect-main"><b>{d.class_name.replaceAll('_', ' ')}</b><span>{d.timestamp || 'Still image'}{d.frame != null ? ` · Frame ${d.frame}` : ''}</span></div><div className="confidence"><span>{Math.round(d.confidence * 100)}%</span><i><b style={{ width: `${d.confidence * 100}%` }}/></i></div>{isVideo && <button className="jump-button" title="Seek to this detection" onClick={() => jumpTo(d)}><MapPin size={12}/></button>}</div>) : <div className="no-detections">No detections in this category.</div>}{visible.length > shownCount && <button className="load-more" onClick={() => setShownCount(n => n + 100)}>Load 100 more ({visible.length - shownCount} remaining)</button>}</div></>}
            </div>
            <div className="tip-card"><div className="tip-icon"><Sparkles size={16}/></div><div><b>Built for faster field reviews</b><p>RoadVision highlights likely defects so your team can focus attention where it matters. Always verify findings before making decisions.</p></div></div>
          </div>
        </section>
        <footer className="page-footer"><span>ROADVISION <i>·</i> PROJECT DEMO</span><span>AI-assisted review <i>·</i> Human verification recommended</span></footer>
      </div>
    </main>
  </div>
}
