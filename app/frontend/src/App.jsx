import Review from './Review.jsx';
import useAttendance from './useAttendance.js';
import Setup from './Setup.jsx';
import Preview from './Preview.jsx';
import Attendance from './Attendance.jsx';
import Diagnostics from './Diagnostics.jsx';
import usePreview from './usePreview.js';

export default function App(){
  const {data,error,pending,action}=useAttendance();
  const frame=usePreview(data?.preview_context);
  return <><header><span className="brand">Attendance Studio</span><span className="workspace-label">Local classroom testing</span></header><main><div className="intro"><h1>Run an attendance session</h1><p>See student names on the feed and watch attendance build.</p></div>{error||data?.status?.error?<div className="error-banner" role="alert">{error||data.status.error}</div>:null}<div className="layout"><Setup data={data} pending={pending} action={action}/><div className="results"><Preview data={data} frame={frame} action={action} pending={pending}/><Attendance data={data} frame={frame}/><Review key={data?.attendance?.session_id} snapshot={data?.attendance}/><Diagnostics data={data} frame={frame}/></div></div></main></>;
}
