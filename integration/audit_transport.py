"""SG4 process transport pressure: bounded queues, resume and visible stall failure."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import zmq
from audit_tracking import ROOT, detection, frame, process_memory


def endpoint():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); return f'tcp://127.0.0.1:{sock.getsockname()[1]}'


def scenario(out,stall):
    a,b=endpoint(),endpoint(); total=3000 if stall else 180
    base=[detection(10+j%16*70,10+j//16*80,student=None,signature=j) for j in range(128 if stall else 30)]
    rss=[]; sent=[]; errors=[]; received=[]
    with zmq.Context() as context, (out/'stderr.log').open('w') as log:
        producer=context.socket(zmq.PUSH); producer.setsockopt(zmq.SNDHWM,1); producer.setsockopt(zmq.SNDTIMEO,100); producer.setsockopt(zmq.LINGER,0)
        consumer=context.socket(zmq.PULL); consumer.setsockopt(zmq.RCVHWM,1); consumer.setsockopt(zmq.RCVBUF,1024); consumer.setsockopt(zmq.LINGER,0)
        producer.connect(a); consumer.connect(b)
        command=[str(ROOT/'build/attendance_tracker.exe'),'ipc','--input-pattern','pull','--output-pattern','push',
            '--input-endpoint',a,'--output-endpoint',b,'--max-frames',str(0 if stall else total),'--output',str(out/'output.jsonl')]
        process=subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        pressure=[0]; stop=threading.Event()
        def feed():
            try:
                for i in range(total):
                    payload=json.dumps(frame(i,base),separators=(',',':'))
                    while not stop.is_set():
                        try: producer.send_string(payload); sent.append(i); break
                        except zmq.Again: pressure[0]+=1
                    if stop.is_set(): break
            except Exception as e: errors.append(str(e))
        sender=threading.Thread(target=feed,daemon=True); start=time.monotonic(); sender.start()
        try:
            while time.monotonic()-start<15:
                size=process_memory(process.pid)
                if size is not None: rss.append(size)
                if process.poll() is not None: break
                if not stall and time.monotonic()-start>=.3 and consumer.poll(100):
                    value=consumer.recv_json(); assert value['frame_id']==len(received)
                    assert len(value['tracks'])==len(base) and all(t['student_id'] is None for t in value['tracks'])
                    received.append(value)
                    if len(received)==total: process.wait(timeout=5); break
                elif stall: stop.wait(.02)
            if stall:
                assert process.poll() is not None and process.returncode!=0,'Stalled consumer did not fail visibly within 15s'
                log.flush(); assert 'downstream send timed out' in (out/'stderr.log').read_text(),'Failure did not identify blocked consumer'
                assert pressure[0]>0,'No backpressure observed'
            else: assert process.poll()==0 and len(received)==total,'Temporary consumer pause lost outputs'
            assert not errors,errors
            assert not rss or max(rss)<128*1024*1024,'SG4 RSS exceeded 128 MiB in bounded pressure test'
            return dict(status='passed',input_faces=len(base),frames_sent=len(sent),frames_received=len(received),
                producer_backpressure_events=pressure[0],peak_rss_bytes=max(rss) if rss else None,
                seconds=time.monotonic()-start,worker_exit_code=process.returncode,
                scope='Single upstream/downstream peer on Windows; pressure failure is expected and requires supervisor restart')
        finally:
            stop.set(); sender.join(timeout=2)
            if process.poll() is None: process.kill(); process.wait(timeout=5)
            # The sending socket is only accessed by the sender until it has joined.
            producer.close(); consumer.close()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); results=[]
    for name,stall in [('pause_and_resume',False),('stalled_consumer',True)]:
        folder=out/name; folder.mkdir(parents=True,exist_ok=True)
        try: result=dict(name=name,**scenario(folder,stall))
        except Exception as e: result=dict(name=name,status='failed',error=str(e))
        results.append(result); print(json.dumps(result),flush=True)
    summary=dict(cases=results,passed=sum(x['status']=='passed' for x in results),failed=sum(x['status']=='failed' for x in results))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return int(summary['failed']>0)


if __name__=='__main__':sys.exit(main())
