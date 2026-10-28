import {useState} from 'react';

function elapsed(value){return value==null?'—':`${(value/1000).toFixed(1)}s`;}
export default function Attendance({data,frame}){
  const [filter,setFilter]=useState('all'),[search,setSearch]=useState('');
  const snapshot=data?.attendance;
  const rows=snapshot?.attendance||Object.entries(data?.library?.roster||{}).map(([student_id,name])=>({student_id,name,status:'Not yet confirmed',streak_frames:0,qualifying_frames:0}));
  const needed=snapshot?.policy.min_frames||60,seconds=(snapshot?.policy.min_duration_ms??3000)/1000;
  const completed=snapshot&&snapshot.state!=='running';
  const inView=new Set(data?.busy&&data.job_mode==='run'?(frame?.tracks||[]).filter(t=>t.student_id).map(t=>t.student_id):[]);
  const marked=rows.filter(row=>row.present).length;
  const shown=rows.filter(row=>(filter==='all'||(filter==='present'?row.present:!row.present))&&
    (row.name+' '+row.student_id).toLowerCase().includes(search.toLowerCase()));
  return <section className="attendance" aria-labelledby="attendance-title">
    <div className="table-heading"><div><h2 id="attendance-title">Attendance</h2><p className="hint">{snapshot?`${data?.session?.label} · ${completed?'Saved session':'Current session'}`:'Enrolled students · Start a session to collect evidence'}</p></div><a className={'secondary compact export '+(!snapshot?'disabled':'')} href={snapshot?'/api/export':'#'} download={`attendance-${snapshot?.session_id||'session'}.csv`} aria-disabled={!snapshot} onClick={e=>{if(!snapshot)e.preventDefault();}}>Export CSV</a></div>
    <div className="attendance-summary"><div><strong>{marked} / {rows.length}</strong><span>Marked Present</span></div><div><strong>{rows.length-marked}</strong><span>{completed?'Unconfirmed / Absent':'Waiting for evidence'}</span></div><div><strong>{inView.size}</strong><span>Identified in view now</span></div></div>
    <div className="attendance-tools"><div className="filters" role="group" aria-label="Attendance filter">{[['all','All students'],['present','Present'],['waiting','Waiting / Absent']].map(([value,label])=><button key={value} aria-pressed={filter===value} className={filter===value?'selected':''} onClick={()=>setFilter(value)}>{label}</button>)}</div><input type="search" aria-label="Search attendance" value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search name or ID"/></div>
    <div className="table-scroll"><table><thead><tr><th>Student</th><th>Status</th><th>Evidence</th><th>Source time</th></tr></thead><tbody>{shown.map(row=>{
      const duration=row.streak_start_ms!=null&&row.streak_last_ms!=null?Math.max(0,(row.streak_last_ms-row.streak_start_ms)/1000):0;
      const progress=row.present?1:Math.min(1,(row.streak_frames||0)/needed,seconds?duration/seconds:1);
      return <tr key={row.student_id}><td><strong>{row.name}</strong><small className="evidence-detail">{row.student_id}{inView.has(row.student_id)?' · In view':''}</small></td><td><span className={'status-pill '+(row.present?'is-present':'is-waiting')}>{row.status}</span>{row.present?<small className="evidence-detail">Marked at {elapsed(row.confirmed_at_ms)}</small>:null}</td><td>{row.present?`${row.qualifying_frames} confirmed frames`:completed?`${row.best_streak_frames||0} / ${needed} best streak`:`${row.streak_frames||0} / ${needed} frames · ${duration.toFixed(1)} / ${seconds}s`}<progress value={progress} max="1" aria-label={`Attendance progress for ${row.name}`}/>{row.average_confidence!=null?<small className="evidence-detail">SG4 confidence {row.average_confidence.toFixed(2)}</small>:null}</td><td>Last seen {elapsed(row.last_seen_ms)}</td></tr>;
    })}{!shown.length?<tr><td colSpan="4">No students match this filter.</td></tr>:null}</tbody></table></div>
    <p className="footer-note">Green boxes mean Present. Amber boxes mean identified, with attendance evidence still building. Source times are elapsed within this session.</p>
    {completed?<p className="footer-note">Absent means insufficient reliable evidence. Compare with your classroom roll call when reviewing the test.</p>:null}
  </section>;
}
