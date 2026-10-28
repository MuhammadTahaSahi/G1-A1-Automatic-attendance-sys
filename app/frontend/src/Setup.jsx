import {useEffect,useState} from 'react';
import RosterNames from './RosterNames.jsx';
const CAMERA_DRIVERS={auto:'Auto (recommended)',dshow:'DirectShow · Windows USB',msmf:'Media Foundation · Windows'};

export default function Setup({data,pending,action}) {
  const [label,setLabel]=useState('Demo session');
  const [sourceType,setSourceType]=useState('demo');
  const [source,setSource]=useState('');
  const [camera,setCamera]=useState(0);
  const [folder,setFolder]=useState('');
  const [frames,setFrames]=useState(60);
  const [seconds,setSeconds]=useState(3);
  const [confidence,setConfidence]=useState(.8);
  const [initialized,setInitialized]=useState(false);
  const [detector,setDetector]=useState('yunet');
  const [tracker,setTracker]=useState('observation');
  const [qualityProfile,setQualityProfile]=useState('standard');
  const [cameraBackend,setCameraBackend]=useState('auto');
  const [resolution,setResolution]=useState('1920x1080'),[expected,setExpected]=useState(''),[diagnostics,setDiagnostics]=useState(true);
  useEffect(()=>{
    if(data&&!initialized){
      const settings=data.settings||{};
      setFolder(data.library?.source_folder||data.defaults.photo_folder);
      setLabel(settings.label||'Demo session');setSourceType(settings.source_type||'demo');
      setSource(settings.source||'');setCamera(settings.camera??0);setResolution(settings.camera_resolution||'1920x1080');
      setExpected(settings.expected_faces??'');setDiagnostics(settings.diagnostics??true);
      setDetector(settings.detector||data.defaults.detector||'yunet');
      setTracker(settings.tracker||data.defaults.tracker||'observation');
      setQualityProfile(settings.quality_profile||data.defaults.quality_profile||'standard');
      const drivers=data.defaults.camera_backends||['auto'];
      setCameraBackend(drivers.includes(settings.camera_backend)?settings.camera_backend:data.defaults.camera_backend||'auto');
      if(settings.policy){setFrames(settings.policy.min_frames);setSeconds(settings.policy.min_duration_ms/1000);setConfidence(settings.policy.min_confidence);}
      setInitialized(true);
    }
  },[data,initialized]);
  const busy=!!data?.busy||pending;
  const mode=data?.job_mode;
  const imported=data?.importing;
  const enrolled=data?.library?.students||0;
  const fewPhotos=Object.values(data?.library?.photo_counts||{}).filter(count=>count<3).length;
  const start=(e)=>{e.preventDefault();action('start',{label,source_type:sourceType,source,camera:Number(camera),photo_folder:folder,
    camera_resolution:resolution,camera_backend:cameraBackend,expected_faces:expected===''?null:Number(expected),diagnostics,detector,tracker,quality_profile:qualityProfile,
    policy:{min_frames:Number(frames),min_duration_ms:Math.round(Number(seconds)*1000),min_confidence:Number(confidence)}});};
  return <aside className="setup">
    <h2>Session setup</h2>
    <p className="setup-guide">1. Import photos &amp; names<br/>2. Choose a source<br/>3. Start, then Stop &amp; save</p>
    <form onSubmit={start}>
      <fieldset disabled={busy||!initialized}>
        <label htmlFor="session-name">Session name</label>
        <input id="session-name" value={label} onChange={e=>setLabel(e.target.value)} maxLength={128} required/>
        <div className="modes" role="group" aria-label="Source type">
          {['demo','video','webcam'].map(type=><button key={type} type="button" aria-pressed={sourceType===type} className={sourceType===type?'selected':''} onClick={()=>setSourceType(type)}>{type[0].toUpperCase()+type.slice(1)}</button>)}
        </div>
        {sourceType==='demo'?<p className="hint">A short recording with one demo identity.</p>:sourceType==='video'?<div className="source-input"><label htmlFor="video-path">Video file path</label><input id="video-path" value={source} onChange={e=>setSource(e.target.value)} placeholder="C:\Videos\classroom.mp4" required/></div>:<div className="source-input">
          <div className="camera-fields"><div><label htmlFor="camera-index">Camera index</label><input id="camera-index" type="number" min="0" max="10" value={camera} onChange={e=>setCamera(e.target.value)} required/></div><div><label htmlFor="camera-resolution">Resolution</label><select id="camera-resolution" value={resolution} onChange={e=>setResolution(e.target.value)}><option value="1920x1080">1080p</option><option value="1280x720">720p</option><option value="640x480">640 × 480</option></select></div></div>
          <label htmlFor="camera-backend">Camera driver</label><select id="camera-backend" value={cameraBackend} onChange={e=>setCameraBackend(e.target.value)}>{(data?.defaults?.camera_backends||['auto']).map(driver=><option key={driver} value={driver}>{CAMERA_DRIVERS[driver]}</option>)}</select>
          <p className="hint">Auto uses DirectShow on Windows for USB webcams. Close Windows Camera before testing. Device indices can differ between drivers; check the image first.</p>
          <button type="button" className="secondary compact" onClick={()=>action('check-camera',{camera:Number(camera),camera_resolution:resolution,camera_backend:cameraBackend})}>Check camera</button>
          <p className="hint">Check shows one image and releases the camera. Initial connection may take a few seconds.</p>
          {data?.camera_check?.state==='starting'?<p className="hint" role="status">Connecting to camera…</p>:null}
          {data?.camera_check?.state==='completed'?<p className="hint" role="status">Camera ready · {data.camera_check.source.width} × {data.camera_check.source.height} · {data.camera_check.source.backend||'Default driver'}</p>:null}
          {data?.camera_check?.error?<p className="error hint" role="alert">{data.camera_check.error}</p>:null}
        </div>}
        <div className="library">
          <label htmlFor="face-detector">Face detector</label>
          <select id="face-detector" value={detector} onChange={e=>setDetector(e.target.value)}><option value="yunet">YuNet · fast CPU profile</option><option value="yunet_classroom">YuNet · classroom detail (960 px)</option><option value="scrfd">SCRFD-2.5G · detailed profile</option></select>
          <p className="hint">Used for sessions and photo import. Change between runs. {detector==='yunet_classroom'?'Classroom detail improves small-face detection and takes longer per frame. Check processing FPS and back-row coverage.':detector==='scrfd'?'SCRFD offers stronger detection on difficult faces. Check processing FPS on this device.':'Fast profile limits input width to 640 px. Try classroom detail if it misses students farther from the camera.'}</p>
          <label htmlFor="face-tracker">Face tracker</label>
          <select id="face-tracker" value={tracker} onChange={e=>setTracker(e.target.value)}><option value="observation">Observation tracker · stable face boxes</option><option value="reentry">Observation + re-entry memory · returning students</option><option value="legacy">Legacy tracker · comparison</option></select>
          <p className="hint">Change between runs. {tracker==='reentry'?'Same as Observation, plus re-entry memory: a student who leaves and comes back gets their identity back after one fresh matching recognition, instead of collecting five new votes.':'Observation tracking tolerates face-box jitter and brief detection gaps. Legacy keeps the previous association algorithm for comparison.'}</p>
          <label htmlFor="face-quality">Face quality for recognition</label>
          <select id="face-quality" value={qualityProfile} onChange={e=>setQualityProfile(e.target.value)}><option value="standard">Standard · blur cutoff 80</option><option value="camera_tolerant">Camera tolerant · blur cutoff 30</option></select>
          <p className="hint">If every detected face is rejected as blurred, try Camera tolerant. It permits softer frames; recognition thresholds and other quality checks stay the same. Photo import always uses Standard.</p>
          <label htmlFor="photo-folder">Student photo folder</label>
          <input id="photo-folder" value={folder} onChange={e=>setFolder(e.target.value)} placeholder="H:\Students"/>
          <button type="button" className="secondary import" onClick={()=>action('import',{folder,detector})}>Import photos</button>
          <p className="hint">One folder per student ID. JPG or PNG. Use 3–5 distinct, clear photos: frontal and slight left/right views, with varied lighting. Duplicate files count once.</p>
          {data?.library?.photo_counts?<p className="hint">{fewPhotos} enrolled student{fewPhotos===1?' has':'s have'} fewer than 3 accepted photos.</p>:null}
          <p className="enrolled">{enrolled} student{enrolled===1?'':'s'} enrolled</p>
        </div>
        <details className="rules">
          <summary>Attendance rules</summary>
          <label htmlFor="frames-required" className="rule-row"><span>Frames required</span><input id="frames-required" type="number" min="1" max="100000" step="1" value={frames} onChange={e=>setFrames(e.target.value)} required/></label>
          <label htmlFor="minimum-time" className="rule-row"><span>Minimum time (seconds)</span><input id="minimum-time" type="number" min="0" max="3600" step=".1" value={seconds} onChange={e=>setSeconds(e.target.value)} required/></label>
          <label htmlFor="confidence" className="rule-row"><span>Minimum confidence</span><input id="confidence" type="number" min="0" max="1" step=".01" value={confidence} onChange={e=>setConfidence(e.target.value)} required/></label>
        </details>
        <details className="test-options"><summary>Classroom test options</summary><label htmlFor="expected-faces">Expected visible faces (optional)</label><input id="expected-faces" type="number" min="0" max="256" step="1" value={expected} onChange={e=>setExpected(e.target.value)} placeholder="Your manual count"/><p className="hint">Compare your count with detections. This does not change attendance.</p><label className="check-row"><input type="checkbox" checked={diagnostics} onChange={e=>setDiagnostics(e.target.checked)}/>Save diagnostic observations</label><p className="hint">Bounded logs for reviewing face quality and track behavior after the test.</p></details>
      </fieldset>
      <div className="actions"><button className="primary" disabled={busy||!data}>Start session</button><button type="button" className="secondary" disabled={!data?.busy||pending||mode==='run'&&data?.status?.state==='stopping'} onClick={()=>action('stop')}>{mode==='import'?'Cancel import':mode==='probe'?'Cancel check':'Stop & save'}</button></div>
    </form>
    {imported?<p className={'task-note '+(imported.state==='failed'?'error':'')} role="status">{imported.state==='importing'?`Importing photos: ${imported.processed||0} / ${imported.total||'…'}`:imported.state==='completed'?`Imported ${imported.library.accepted_photos} photo${imported.library.accepted_photos===1?'':'s'} for ${imported.library.students} student${imported.library.students===1?'':'s'}.`:imported.error}</p>:null}
    <RosterNames data={data} pending={pending} action={action}/>
  </aside>;
}
