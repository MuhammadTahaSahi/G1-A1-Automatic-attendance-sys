const REASONS={too_small:'Face too small',blur:'Blurred face',underexposed:'Too dark',overexposed:'Too bright',pose_yaw:'Face turned sideways',pose_pitch:'Face tilted up/down',pose_roll:'Face tilted sideways',landmarks_unavailable:'Landmarks unavailable',pose_unreliable:'Pose uncertain',alignment_unreliable:'Alignment uncertain',low_quality_score:'Low quality score'};

export default function Diagnostics({data,frame}){
  const status=data?.status||{},session=data?.session;
  const check=data?.preview_context?.type==='probe';
  const candidate=check?data?.camera_check?.source:status.source;
  const source=candidate?.width&&candidate?.height?candidate:null;
  const sourceText=source?`${source.width} × ${source.height} · ${source.fps>0?`${Number(source.fps).toFixed(1)} source FPS`:'Source FPS unavailable'}${source.backend?` · ${source.backend}${source.capture_format?` · ${source.capture_format}`:''} · camera ${source.camera_index}`:''}`:'Waiting for source';
  const live=data?.preview_context?.type==='session'?frame?.live||{}:{};
  const expected=check?null:session?.expected_faces;
  const detector=session?.detector||status.provenance?.detector?.name||(session?'scrfd':null);
  const inputWidth=status.provenance?.detector_config?.max_input_width||(detector==='yunet_classroom'?960:640);
  const detectorLabel=detector==='yunet'||detector==='yunet_classroom'?`YuNet · ${inputWidth} px width limit`:detector==='scrfd'?'SCRFD-2.5G · 1920 px long-side cap':'Waiting for session';
  const tracker=session?.tracker||status.provenance?.tracker_algorithm||'legacy';
  const trackerLabel=session?(tracker==='observation'?'Observation tracker':tracker==='reentry'?'Observation + re-entry memory':'Legacy tracker'):'Waiting for session';
  const reasons=Object.entries(check?{}:status.quality_reasons||{}).sort((a,b)=>b[1]-a[1]).slice(0,6);
  const canDownload=!!data?.attendance&&!data?.busy;
  const qualityProfile=session?.quality_profile||'standard';
  const blurCutoff=status.provenance?.quality_config?.min_blur_variance??session?.quality_config?.min_blur_variance??80;
  const faceReadings=(check?[]:frame?.faces||[]).slice(0,6);
  const stages=status.stages||[];
  const recognitionBlocked=!check&&stages[0]?.detections>0&&stages[1]?.accepted===0;
  return <details className="diagnostics" open><summary>Classroom diagnostics</summary>
    <p className="hint">{check?'Last session detector':'Session detector'}: <strong>{detectorLabel}</strong></p>
    <p className="hint">Session tracker: <strong>{trackerLabel}</strong></p>
    {!check&&session?<p className="hint">Face quality: <strong>{qualityProfile==='camera_tolerant'?'Camera tolerant':'Standard'} · blur cutoff {blurCutoff}</strong></p>:null}
    {recognitionBlocked?<p className="error hint" role="status">Recognition has not run: all detected faces failed quality checks. {status.quality_reasons?.blur?'Try Camera tolerant quality, improve focus or add front lighting.':'Review the quality reasons below.'}</p>:null}
    {faceReadings.length?<ul className="hint">{faceReadings.map((face,index)=><li key={index}>Face {index+1}: {face.recognition==='known'?'Recognition matched':face.recognition==='unknown'?'No recognition match':'Recognition skipped'}{face.blur_variance!=null?` · blur ${face.blur_variance.toFixed(1)} / cutoff ${face.min_blur_variance??blurCutoff}`:''}{face.cosine!=null?` · similarity ${face.cosine.toFixed(3)}`:''}{face.match_reason==='below_threshold'?' · below similarity cutoff':face.match_reason==='ambiguous'?' · ambiguous match':''}</li>)}</ul>:null}
    <div className="diagnostic-heading"><p className="hint">Use these readings to review camera coverage and rejected faces.</p><a className={'secondary compact '+(!canDownload?'disabled':'')} aria-disabled={!canDownload} href={canDownload?'/api/report':'#'} download={`classroom-test-${session?.session_id||'session'}.zip`} onClick={e=>{if(!canDownload)e.preventDefault();}}>Download test report</a></div>
    <div className="diagnostic-grid"><div><strong>{live.detected??'—'}</strong><span>Detected in this frame</span></div><div><strong>{live.accepted??'—'}</strong><span>Quality accepted</span></div><div><strong>{live.unknown??'—'}</strong><span>Accepted but unknown</span></div><div><strong>{live.rejected??'—'}</strong><span>Quality rejected</span></div></div>
    {expected!=null?<p className="comparison">Manual expected count: {expected}. {live.detected!=null?`Detector count: ${live.detected} (${live.detected-expected>=0?'+':''}${live.detected-expected}).`:'Waiting for a frame.'} A count match alone does not establish accuracy.</p>:null}
    <dl className="diagnostic-facts">
      <div><dt>{check?'Camera check source':'Actual source'}</dt><dd>{sourceText}</dd></div>
      <div><dt>Processing</dt><dd>{check?'Camera check only; no attendance processing':status.frames?`${Number(status.processing_fps).toFixed(1)} frames/s · ${Number(status.preview_latency_ms||0).toFixed(0)} ms last-frame processing latency`:'Waiting for results'}</dd></div>
      {!check?<><div><dt>Live capture skips</dt><dd>{status.dropped_capture_frames||0} {source?.type==='webcam'?'· Newest frame is used':'· Videos process every frame'}</dd></div><div><dt>Stage averages</dt><dd>{status.mean_stage_ms?status.mean_stage_ms.map((value,index)=>`SG${index+1} ${value.toFixed(1)} ms`).join(' · '):'Waiting for results'}</dd></div></>:null}
    </dl>
    {reasons.length?<div className="rejection-summary"><strong>Quality reasons across this session</strong><ul>{reasons.map(([reason,count])=><li key={reason}>{REASONS[reason]||reason.replaceAll('_',' ')} <span>{count}</span></li>)}</ul></div>:<p className="hint">{check?'Camera check does not run face quality or recognition.':status.frames?'No quality rejections recorded.':'Quality reasons will appear here.'}</p>}
    <p className="hint">Switch the feed to Face quality to locate rejected faces. Stop &amp; save before downloading the report.{session?.diagnostics===false?' Observation logs are disabled for this session.':' Observation logs rotate at 32 MiB per session.'}</p>
  </details>;
}
