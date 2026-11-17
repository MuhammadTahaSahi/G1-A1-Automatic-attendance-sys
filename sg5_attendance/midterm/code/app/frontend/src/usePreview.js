import {useEffect,useState} from 'react';

export default function usePreview(context){
  const [frame,setFrame]=useState(null);
  const key=context?.key;
  useEffect(()=>{
    setFrame(null);
    if(!key)return;
    const abort=new AbortController();
    let timer,after=-1;
    async function poll(){
      try{
        const response=await fetch(`/api/preview-frame?context=${encodeURIComponent(key)}&after=${after}`,{signal:abort.signal});
        if(response.ok&&response.status!==204){
          const next=await response.json();
          if(next.context===key){after=next.frame_id;setFrame(next);}
        }
      }catch(error){if(error.name!=='AbortError')setFrame(current=>current);}
      if(!abort.signal.aborted)timer=setTimeout(poll,250);
    }
    poll();
    return()=>{abort.abort();clearTimeout(timer);};
  },[key]);
  return frame?.context===key?frame:null;
}
