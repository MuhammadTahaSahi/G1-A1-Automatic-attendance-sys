import {useEffect, useState} from 'react';

export default function Review({snapshot}) {
  const [journal,setJournal]=useState(null), [error,setError]=useState('');
  const [reviewer,setReviewer]=useState(''), [search,setSearch]=useState('');
  const [filter,setFilter]=useState('All'), [busy,setBusy]=useState(false);
  const session=snapshot?.session_id;
  async function request(change) {
    const response=await fetch('/api/review',change ? {
      method:'POST',headers:{'Content-Type':'application/json','X-Attendance-UI':'1'},
      body:JSON.stringify({session,revision:journal.revision,reviewer,...change})
    } : {cache:'no-store'});
    const result=await response.json();
    if (!response.ok) throw Error(result.error);
    if (!change && result.session===session) setJournal(result);
  }
  useEffect(()=>{
    if(session && snapshot.state!=='running') request().catch(e=>setError(e.message));
  },[session,snapshot?.state]);
  async function save(change){
    setBusy(true); setError('');
    try { await request(change); await request(); }
    catch(e){ setError(e.message); }
    finally { setBusy(false); }
  }
  if(!session || snapshot.state==='running') return null;
  const rows=snapshot.attendance, count=rows.filter(r=>r.present).length;
  const done=Object.keys(journal?.decisions||{}).length;
  return <section className="attendance">
    <h2>Attendance review</h2>
    <p>Session {snapshot.state} {snapshot.state!=='completed' && '· Incomplete'}. Missing evidence cannot establish physical absence. Verify each identity against an independent record.</p>
    {error && <p role="alert">{error} <button onClick={()=>location.reload()}>Refresh review</button></p>}
    {journal && <>
      <p>{count} proposed Present · {rows.length-count} insufficient evidence · {rows.length-done} pending · {done} reviewed</p>
      <div className="attendance-tools">
        <input aria-label="Search review" placeholder="Search name or ID" value={search} onChange={e=>setSearch(e.target.value)}/>
        <select aria-label="Review status" value={filter} onChange={e=>setFilter(e.target.value)}>
          {['All','Pending','Flagged','Reviewed'].map(x=><option key={x}>{x}</option>)}
        </select>
      </div>
      {!journal.final && <label>Reviewer ID<input value={reviewer} maxLength={128} onChange={e=>setReviewer(e.target.value)}/></label>}
      {rows.map(r=>{
        const id=r.student_id, item=journal.decisions[id], flags=journal.flags[id];
        if(!(id+' '+r.name).toLowerCase().includes(search.toLowerCase()) ||
           (filter==='Flagged' && !flags.length) || (filter==='Pending' && item) ||
           (filter==='Reviewed' && !item)) return null;
        return <details key={id} style={{padding:'12px 0',borderBottom:'1px solid #ccd6df'}}>
          <summary style={{cursor:'pointer'}}>{r.name} · {id} · Automatic {r.status} · {item?'Reviewed '+item.decision:'Pending'} {flags.join(' · ')}</summary>
          <p>{r.qualifying_frames} qualifying observations · Best streak {r.best_streak_frames} frames / {r.best_streak_duration_ms} ms · Mean confidence {r.average_confidence?.toFixed(3)??'—'} · First / last (ms) {r.first_seen_ms??'—'} / {r.last_seen_ms??'—'} · {r.track_segments} track segments</p>
          {journal.history.filter(e=>e.student===id).map(e=><p key={e.revision}>{e.stamp} · {e.reviewer} · {e.decision} {e.reason} {e.comment}</p>)}
          {!journal.final && <form onSubmit={e=>{e.preventDefault();save({student:id,...Object.fromEntries(new FormData(e.currentTarget))});}}>
            <label>Teacher decision<select name="decision" required defaultValue=""><option value="">Choose decision</option><option>Present</option><option>Absent</option></select></label>
            <label>Correction reason<input name="reason" placeholder="Required for changes" maxLength={500}/></label>
            <label>Comment<input name="comment" maxLength={1000}/></label>
            <button disabled={busy||!reviewer.trim()}>Save review</button>
          </form>}
        </details>;
      })}
      {journal.final ? <p>Finalized by {journal.final.reviewer} · {journal.final.stamp} <a href={'/api/reviewed.csv?session='+encodeURIComponent(session)}>Export reviewed attendance</a></p> :
        <button disabled={busy||done!==rows.length||!reviewer.trim()} onClick={()=>{
          if(window.confirm('Lock all reviewed decisions for this '+snapshot.state+' session? This cannot be undone.')) save({confirm:true});
        }}>Finalize review</button>}
    </>}
  </section>;
}
