import {useCallback, useEffect, useState} from 'react';

export default function useAttendance() {
  const [data,setData]=useState(null);
  const [error,setError]=useState('');
  const [pending,setPending]=useState(false);
  const refresh=useCallback(async(signal)=>{
    const response=await fetch('/api/state',{signal});
    if(!response.ok) throw new Error('Could not read local app state');
    setData(await response.json());
  },[]);
  useEffect(()=>{
    const controller=new AbortController();
    let timer;
    const poll=async()=>{
      try {await refresh(controller.signal);} catch(e){if(e.name!=='AbortError') setError(e.message);}
      if(!controller.signal.aborted) timer=setTimeout(poll,500);
    };
    poll();
    return ()=>{controller.abort();clearTimeout(timer);};
  },[refresh]);
  const action=useCallback(async(path,value={})=>{
    setPending(true);setError('');
    try {
      const response=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Attendance-UI':'1'},body:JSON.stringify(value)});
      const result=await response.json();
      if(!response.ok) throw new Error(result.error||'Action failed');
      await refresh();
      return true;
    } catch(e){setError(e.message);return false;} finally {setPending(false);}
  },[refresh]);
  return {data,error,pending,action};
}
