function loadImage(url){return new Promise((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=()=>reject(new Error('Could not create snapshot'));image.src=url;});}

export async function downloadSnapshot(frame,overlay,mode){
  const canvas=document.createElement('canvas');
  canvas.width=frame.width;canvas.height=frame.height;
  const context=canvas.getContext('2d');
  let overlayURL;
  if(overlay){
    const svg=overlay.cloneNode(true);
    svg.setAttribute('xmlns','http://www.w3.org/2000/svg');
    svg.setAttribute('width',frame.width);svg.setAttribute('height',frame.height);
    const serialized=new XMLSerializer().serializeToString(svg);
    const encoded=btoa(new TextEncoder().encode(serialized).reduce((text,byte)=>text+String.fromCharCode(byte),''));
    overlayURL='data:image/svg+xml;base64,'+encoded;
  }
  // Freeze both the pixels and SVG before any asynchronous image decoding.
  context.drawImage(await loadImage('data:image/jpeg;base64,'+frame.jpeg),0,0,canvas.width,canvas.height);
  if(overlayURL)context.drawImage(await loadImage(overlayURL),0,0,canvas.width,canvas.height);
  const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
  if(!blob)throw new Error('Could not save snapshot');
  const bytes=new Uint8Array(await blob.arrayBuffer());
  let binary='';
  for(let offset=0;offset<bytes.length;offset+=8192)binary+=String.fromCharCode(...bytes.subarray(offset,offset+8192));
  const response=await fetch('/api/snapshot',{method:'POST',headers:{'Content-Type':'application/json','X-Attendance-UI':'1'},
    body:JSON.stringify({context:frame.context,frame_id:frame.frame_id,mode,png:btoa(binary)})});
  const result=await response.json();
  if(!response.ok)throw new Error(result.error||'Could not save snapshot');
  const url='/api/snapshot?context='+encodeURIComponent(frame.context),link=document.createElement('a');
  link.href=url;link.download=`classroom-${frame.context}-frame-${frame.frame_id}.png`;link.click();
  return {...result,url};
}
