import {useState} from 'react';

function Editor({roster,busy,action,onSaved,onDirty}){
  const [names,setNames]=useState(roster),[search,setSearch]=useState(''),[page,setPage]=useState(0);
  const rows=Object.keys(names).filter(id=>(id+' '+names[id]).toLowerCase().includes(search.toLowerCase()));
  const pages=Math.max(1,Math.ceil(rows.length/30)),current=Math.min(page,pages-1);
  async function save(event){event.preventDefault();if(await action('roster',{roster:names}))onSaved();}
  return <form className="name-editor" onSubmit={save}><fieldset disabled={busy}>
    <p className="hint">Names appear on face boxes and exports. Student IDs stay the same.</p>
    <label htmlFor="name-search">Find student</label><input id="name-search" type="search" value={search} onChange={e=>{setSearch(e.target.value);setPage(0);}} placeholder="Name or student ID"/>
    {rows.slice(current*30,current*30+30).map(id=><label className="name-row" key={id}><span>{id}</span><input aria-label={`Display name for ${id}`} value={names[id]} maxLength={128} required onChange={e=>{onDirty();setNames({...names,[id]:e.target.value});}}/></label>)}
    {pages>1?<div className="pagination"><button type="button" className="secondary compact" disabled={current===0} onClick={()=>setPage(current-1)}>Previous</button><span>{current+1} / {pages}</span><button type="button" className="secondary compact" disabled={current===pages-1} onClick={()=>setPage(current+1)}>Next</button></div>:null}
    <button className="secondary compact">Save student names</button></fieldset></form>;
}

export default function RosterNames({data,pending,action}){
  const roster=data?.library?.roster||{};
  const [saved,setSaved]=useState(false);
  return <details className="roster-names"><summary>Student names</summary><Editor key={JSON.stringify(roster)} roster={roster} busy={data?.busy||pending||!data} action={action} onSaved={()=>setSaved(true)} onDirty={()=>setSaved(false)}/>{saved?<p className="hint" role="status">Names saved for the next session.</p>:null}<p className="hint">For bulk names, add student_id,name columns in students.csv to your photo folder before importing.</p></details>;
}
