"""Select an explicitly labeled SG-2 accepted face and retain it for enrollment."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sg3_recognition.gallery import valid_id
from sg3_recognition.model import default_profile
from sg3_recognition.protocol import validate_input
from sg3_recognition.storage import load_aligned_rgb


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-jsonl',type=Path,required=True)
    p.add_argument('--artifact-root',type=Path,required=True)
    p.add_argument('--frame-id',type=int,required=True)
    p.add_argument('--face-index',type=int,required=True)
    p.add_argument('--student-id',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();valid_id(args.student_id)
    profile=default_profile();selected=None
    with args.input_jsonl.open(encoding='utf-8') as file:
        for line in file:
            if not line.strip():continue
            m=json.loads(line)
            if m['frame_id']!=args.frame_id:continue
            validate_input(m)
            if m['processor']['mode']!='quality' or any(m['normalization'][k]!=profile[k] for k in ('size','color_space','layout','dtype','mean','std')):
                raise ValueError('Enrollment requires real compatible SG-2 output')
            for face in m['faces']:
                if face['face_index']==args.face_index:
                    if selected is not None:raise ValueError('Ambiguous frame/face selection across streams')
                    if not face['accepted']:raise ValueError('SG-2 rejected this enrollment face; use a better reference')
                    selected=(m,face)
    if selected is None:raise ValueError('Requested accepted face not found')
    m,face=selected;rgb=load_aligned_rgb(face['aligned_face'],args.artifact_root,profile)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256((args.student_id+'|'+m['stream_id']+'|'+str(args.frame_id)+'|'+str(args.face_index)).encode()).hexdigest()
    image=args.output_dir/(key+'.npy');np.save(image,rgb,allow_pickle=False)
    manifest=args.output_dir/(key+'.jsonl')
    manifest.write_text(json.dumps({'student_id':args.student_id,'sample_id':key,'aligned_rgb':str(image.resolve())})+'\n')
    (args.output_dir/(key+'.source.json')).write_text(json.dumps({'module':'SG3','student_id':args.student_id,'source_stream':m['stream_id'],'frame_id':args.frame_id,'face_index':args.face_index,'quality':face['quality'],'source_rgb_descriptor':face['aligned_face'],'sg2_processor':m['processor']},indent=2)+'\n')
    print(manifest.resolve())


if __name__=='__main__':main()
