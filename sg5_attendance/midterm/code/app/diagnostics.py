"""Coherent preview metadata and bounded classroom-test diagnostics."""
import base64
from collections import Counter
import json
from pathlib import Path
from .common import atomic_json

REASONS={'too_small':'Face too small','blur':'Blurred face','underexposed':'Too dark',
         'overexposed':'Too bright','pose_yaw':'Face turned sideways','pose_pitch':'Face tilted up/down',
         'pose_roll':'Face tilted sideways','landmarks_unavailable':'Landmarks unavailable',
         'pose_unreliable':'Pose uncertain','alignment_unreliable':'Alignment uncertain','low_quality_score':'Low quality score',
         'source_frame_unavailable':'Source frame unavailable'}


def quality_label(reasons):
    return ', '.join(REASONS.get(reason,reason.replace('_',' ')) for reason in reasons)


def progress(student,policy,timestamp):
    if student['present']:
        return 1.
    count=min(1.,student['streak_frames']/policy.min_frames)
    duration=timestamp-student['streak_start_ms'] if student['streak_start_ms'] is not None else 0
    elapsed=min(1.,duration/policy.min_duration_ms) if policy.min_duration_ms else 1.
    return min(count,elapsed)


def observations(sg2,audit,sg4,engine,*,min_blur_variance=None):
    tracks=[]
    for track in sg4['tracks']:
        if not track['observed']:
            continue
        identity=track['student_id']
        student=engine.students.get(identity)
        present=bool(student and student['present'])
        identified=bool(student and track['identity_state']=='confirmed' and track['state']=='confirmed')
        tracks.append(dict(track_id=track['track_id'],bbox=track['bbox'],student_id=identity if identified else None,
                           name=student['name'] if identified else None,
                           state='present' if present and identified else 'identified' if identified else 'pending',
                           confidence=track['confidence'],
                           streak_frames=student['streak_frames'] if identified else 0,
                           min_frames=engine.policy.min_frames,
                           progress=progress(student,engine.policy,sg4['timestamp_ms']) if identified else 0.))
    faces=[]
    for quality,match in zip(sg2['faces'],audit['faces']):
        faces.append(dict(bbox=quality['bbox'],accepted=quality['accepted'],quality=quality['quality'],
                          recognition=match['status'],reasons=quality['rejection_reasons'],
                          blur_variance=(quality.get('metrics') or {}).get('blur_variance'),
                          min_blur_variance=min_blur_variance,
                          cosine=match.get('cosine'),match_reason=match.get('reason'),
                          label='Quality accepted' if quality['accepted'] else quality_label(quality['rejection_reasons'])))
    reasons=Counter(reason for face in sg2['faces'] for reason in face['rejection_reasons'])
    return dict(tracks=tracks,faces=faces,quality_reasons=dict(reasons),
                live=dict(detected=len(faces),accepted=sum(f['accepted'] for f in faces),
                          known=sum(m['status']=='known' for m in audit['faces']),
                          unknown=sum(m['status']=='unknown' for m in audit['faces']),
                          rejected=sum(not f['accepted'] for f in faces),
                          identified_tracks=sum(t['student_id'] is not None for t in tracks),
                          pending_tracks=sum(t['student_id'] is None for t in tracks),
                          marked=sum(s['present'] for s in engine.students.values())))


def save_preview(workspace,image,*,frame_id,timestamp_ms,details,context):
    import cv2
    # A single atomic object binds the exact pixels to their boxes and names.
    # It supports Unicode labels in the browser without OpenCV's ASCII font.
    height,width=image.shape[:2]
    scale=min(1.,1280/width,720/height)
    pixels=cv2.resize(image,(round(width*scale),round(height*scale))) if scale<1 else image
    okay,encoded=cv2.imencode('.jpg',pixels,[cv2.IMWRITE_JPEG_QUALITY,85])
    if not okay:
        raise RuntimeError('Cannot encode preview')
    bundle=dict(version=1,context=context,frame_id=frame_id,timestamp_ms=timestamp_ms,
                width=width,height=height,jpeg=base64.b64encode(encoded.tobytes()).decode('ascii'),**details)
    atomic_json(Path(workspace)/'preview.json',bundle)


class DiagnosticLog:
    """Four rotating segments, 32 MiB total; no embeddings or tensor payloads."""
    def __init__(self,root,max_bytes=8*1024*1024,segments=4):
        self.root=Path(root)
        self.max_bytes,self.segments=max_bytes,segments
        self.number,self.size=0,0
        self.file=None
        self.ranges={}

    def append(self,row):
        data=(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf-8')
        if len(data)>self.max_bytes:
            raise ValueError('One diagnostic frame exceeds the log quota')
        if self.file is None or self.size+len(data)>self.max_bytes:
            if self.file:
                self.file.close()
                self.number=(self.number+1)%self.segments
            name=f'observations-{self.number}.jsonl'
            self.file=(self.root/name).open('wb')
            self.size=0
            self.ranges[name]=dict(first_frame=row['frame_id'],last_frame=row['frame_id'])
        self.file.write(data)
        self.file.flush()
        self.size+=len(data)
        self.ranges[f'observations-{self.number}.jsonl']['last_frame']=row['frame_id']

    def close(self):
        if self.file:
            self.file.close()
        atomic_json(self.root/'diagnostic_manifest.json',dict(segments=self.ranges,max_bytes=self.max_bytes*self.segments))
