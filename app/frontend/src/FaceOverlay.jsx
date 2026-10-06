const COLORS={present:'#08735a',identified:'#9a5600',pending:'#526174',accepted:'#007a8d',rejected:'#a32529'};
function shorten(text,limit=38){return [...text].length>limit?[...text].slice(0,limit-1).join('')+'…':text;}

export default function FaceOverlay({frame,mode,overlayRef}){
  if(!frame||mode==='clean')return null;
  const font=Math.max(18,Math.min(36,frame.width/55));
  const items=mode==='quality'?(frame.faces||[]).map((face,index)=>({key:index,
    bbox:{x:face.bbox[0],y:face.bbox[1],width:face.bbox[2],height:face.bbox[3]},
    state:face.accepted?'accepted':'rejected',title:face.label,
    first:shorten(face.label),second:face.accepted?`Identity: ${face.recognition}`:'Excluded from recognition'})):
    (frame.tracks||[]).map(track=>({key:track.track_id,bbox:track.bbox,state:track.state,
      title:`${track.name||'Unidentified face'} · ${track.student_id||'no student ID'} · ${track.state}`,
      first:shorten(track.name||'Unidentified face'),
      second:track.state==='present'?`${track.student_id} · Present`:
        track.state==='identified'?`${track.student_id} · Waiting ${track.streak_frames}/${track.min_frames}`:`Track ${track.track_id} · Identity pending`}));
  return <svg ref={overlayRef} className="face-overlay" viewBox={`0 0 ${frame.width} ${frame.height}`} preserveAspectRatio="xMidYMid meet" aria-label={mode==='quality'?'Face quality boxes':'Student names and attendance boxes'}>
    {items.map(item=>{
      const b=item.bbox,color=COLORS[item.state],height=font*2.65;
      const width=Math.min(frame.width,Math.max([...item.first].length,[...item.second].length)*font*.62+font);
      const x=Math.max(0,Math.min(b.x,frame.width-width));
      const y=Math.max(0,Math.min(b.y>=height?b.y-height:b.y+b.height,frame.height-height));
      return <g key={item.key} data-state={item.state}><title>{item.title}</title>
        <rect x={b.x} y={b.y} width={Math.max(0,b.width)} height={Math.max(0,b.height)} fill="none" stroke={color} strokeWidth={Math.max(2,font/9)}/>
        <rect x={x} y={y} width={width} height={height} rx="3" fill={color} fillOpacity="0.94"/>
        <text x={x+font*.5} y={y+font*1.03} fontFamily="Segoe UI, Arial, sans-serif" fontSize={font} fontWeight="600" fill="white">{item.first}</text>
        <text x={x+font*.5} y={y+font*2.14} fontFamily="Segoe UI, Arial, sans-serif" fontSize={font*.88} fill="white">{item.second}</text>
      </g>;
    })}
  </svg>;
}
