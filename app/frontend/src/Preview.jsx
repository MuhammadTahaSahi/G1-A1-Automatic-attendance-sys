import {useEffect,useRef,useState} from 'react';
import FaceOverlay from './FaceOverlay.jsx';
import {downloadSnapshot} from './previewDownload.js';

const STAGES=['Detection','Quality','Identity','Tracking','Attendance'];
function detail(stage,index){
  if(!stage?.frames)return 'Waiting';
  return index===0?`${stage.detections} faces · ${stage.frames} frames`:index===1?`${stage.accepted} accepted · ${stage.rejected} rejected`:index===2?`${stage.known} known · ${stage.unknown} unknown`:index===3?`${stage.observed} observations`:`${stage.present} present`;
}
export default function Preview({data,frame,action,pending}){
  const [mode,setMode]=useState('names'),[expanded,setExpanded]=useState(false),[message,setMessage]=useState('');
  const [saved,setSaved]=useState(null),[saving,setSaving]=useState(false);
  const viewer=useRef(null),overlay=useRef(null);
  const status=data?.status||{},probe=data?.preview_context?.type==='probe';
  const running=data?.busy&&data?.job_mode==='run',frames=status.frames||0;
  const age=status.updated_unix_ms?Math.max(0,(Date.now()-status.updated_unix_ms)/1000):0;
  const stalled=running&&status.state!=='stopping'&&age>(status.state==='starting'?10:3);
  const text=probe?(data.camera_check?.state==='completed'?'Camera check passed · Camera released':data.camera_check?.state==='failed'?'Camera check failed':'Checking camera…'):
    status.state==='running'?`Running · ${frames} frames · ${(status.processing_fps||0).toFixed(1)} FPS`:
    status.state==='stopping'?'Stopping and saving…':status.state==='starting'?'Starting the five stages…':status.state==='completed'?`Completed · ${frames} frames`:
    status.state==='stopped'?`Stopped and saved · ${frames} frames`:status.state==='interrupted'?'Session interrupted':'Ready to start';
  useEffect(()=>{
    const changed=()=>setExpanded(!!document.fullscreenElement);
    const escape=e=>{if(e.key==='Escape'){setExpanded(false);if(document.fullscreenElement)document.exitFullscreen().catch(()=>{});}};
    document.addEventListener('fullscreenchange',changed);document.addEventListener('keydown',escape);
    return()=>{document.removeEventListener('fullscreenchange',changed);document.removeEventListener('keydown',escape);};
  },[]);
  useEffect(()=>{setMessage('');setSaved(null);},[data?.preview_context?.key]);
  async function toggleFullscreen(){
    if(document.fullscreenElement){await document.exitFullscreen();return;}
    if(expanded){setExpanded(false);return;}
    try{await viewer.current.requestFullscreen();}catch{setExpanded(true);}
  }
  async function snapshot(){
    setSaving(true);
    try{setSaved(await downloadSnapshot(frame,overlay.current,mode));setMessage('Snapshot saved locally with the current boxes.');}
    catch(error){setMessage(error.message);}
    finally{setSaving(false);}
  }
  const live=frame?.live||{};
  return <>
    <section ref={viewer} className={'viewer '+(expanded?'expanded':'')} aria-label="Live classroom viewer">
      <div className="preview-heading"><div><h2>Live feed &amp; face boxes</h2><p role="status">{text}</p></div><div className="viewer-actions"><button type="button" className="secondary compact" onClick={toggleFullscreen}>{expanded?'Close large view':'Full screen'}</button>{running?<button className="secondary compact stop-live" disabled={pending||status.state==='stopping'} onClick={()=>action('stop')}>Stop &amp; save</button>:null}</div></div>
      <div className="preview-toolbar"><label htmlFor="overlay-mode">Show</label><select id="overlay-mode" value={mode} onChange={e=>setMode(e.target.value)}><option value="names">Names &amp; attendance</option><option value="quality">Face quality</option><option value="clean">Clean feed</option></select><button className="secondary compact" onClick={snapshot} disabled={!frame||saving}>{saving?'Saving…':'Save snapshot'}</button></div>
      <div className="preview">
        {frame?<><img src={'data:image/jpeg;base64,'+frame.jpeg} alt={probe?'Camera check image':'Current source image with student boxes'}/><FaceOverlay frame={frame} mode={mode} overlayRef={overlay}/></>:
          <div className="empty-preview"><svg width="78" height="68" viewBox="0 0 94 80" fill="none" stroke="currentColor" strokeWidth="4.5" strokeLinejoin="round"><path d="M13 19H28L35 7H59L66 19H81Q89 19 89 27V64Q89 72 81 72H13Q5 72 5 64V27Q5 19 13 19Z"/><circle cx="47" cy="44" r="15"/></svg><h3>Your feed will appear here</h3><p>Import student photos, then check a webcam or start a video session.</p></div>}
        {stalled?<span className="preview-message warning" role="status">Waiting for a new result · Last update {age.toFixed(0)}s ago</span>:null}
        {frame&&!running&&!probe?<span className="preview-message">Saved final frame · {data?.session?.label}</span>:null}
        {frame&&probe?<span className="preview-message">Camera check only · No attendance recorded</span>:null}
      </div>
      <div className="feed-bottom"><div className="legend"><span className="legend-present">Present</span><span className="legend-identified">Identified, waiting</span><span className="legend-pending">Identity pending</span></div>{frame?<p>{frame.width} × {frame.height} · Source {(frame.timestamp_ms/1000).toFixed(1)}s{!probe?` · ${live.detected||0} faces · ${live.marked||0} marked`:''}</p>:null}</div>
      {message?<p className="hint" role="status">{message} {saved?.context===frame?.context?<a href={saved.url} download={`classroom-frame-${saved.frame_id}.png`}>Download snapshot</a>:null}</p>:null}
    </section>
    {!probe?<div className="stages" aria-label="Five-stage pipeline">{STAGES.map((name,i)=><div className="stage" key={name}><span>SG{i+1}</span><strong>{name}</strong><small>{detail(status.stages?.[i],i)}</small></div>)}</div>:<p className="hint">Start a session to run all five stages. Attendance below refers to the last session.</p>}
  </>;
}
