"""Create explicitly labeled demo enrollment/probes from existing SG-2 alignments."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from sg3_recognition.gallery import enroll,Gallery
from sg3_recognition.model import OnnxEmbedder,rgb_tensor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--known-png',type=Path,required=True,help='An existing accepted SG-2 aligned portrait PNG')
    p.add_argument('--known-video',type=Path,required=True,help='Existing real-detector demo of the same known portrait')
    p.add_argument('--unknown-sg2-jsonl',type=Path,required=True,help='Archived accepted SG-2 alignments of unenrolled demo subjects')
    p.add_argument('--unknown-artifact-root',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    known=cv2.cvtColor(cv2.imread(str(args.known_png)),cv2.COLOR_BGR2RGB)
    if known.shape!=(112,112,3):raise ValueError('Expected a 112x112 known fixture')
    first=json.loads(args.unknown_sg2_jsonl.read_text().splitlines()[0])
    unknown=[];sources=[]
    for face in first['faces']:
        if not face['accepted']:continue
        descriptor=face['aligned_face'];path=Path(descriptor['path'])
        if descriptor['expires_at_unix_ms'] is not None or not path.resolve().is_relative_to(args.unknown_artifact_root.resolve()):
            raise ValueError('Use explicit archived unknown fixtures under the configured root')
        rgb=np.load(path,allow_pickle=False)
        if rgb.shape!=(112,112,3) or rgb.dtype!=np.uint8:raise ValueError('Invalid unknown fixture')
        unknown.append(rgb);sources.append({'face_index':face['face_index'],'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if len(unknown)<4:raise ValueError('Need four explicitly unenrolled demo portraits')
    def save(name,rgb):
        path=out/name;np.save(path,rgb,allow_pickle=False);return path
    known_path=save('demo_known.npy',known)
    model=OnnxEmbedder();embedding=model.embed(rgb_tensor(known,model.profile)[None])[0]
    sha=hashlib.sha256(known_path.read_bytes()).hexdigest()
    gallery_path=out/'demo_gallery.sqlite'
    enroll(gallery_path,model.profile,[('DEMO-001','reference',embedding,sha)])
    enrollment=[{'student_id':'DEMO-001','sample_id':'reference','aligned_rgb':str(known_path)}]
    manifests={'enrollment':enrollment,'calibration':[],'evaluation':[]}
    for role,factors,selection in (('calibration',(0.88,1.08),range(0,len(unknown)//2)),('evaluation',(0.95,1.15),range(len(unknown)//2,len(unknown)))):
        for i,factor in enumerate(factors):
            rgb=np.clip(known.astype(np.float32)*factor,0,255).astype(np.uint8)
            path=save(f'{role}_known_{i}.npy',rgb)
            manifests[role].append({'student_id':'DEMO-001','aligned_rgb':str(path)})
        for i in selection:
            path=save(f'{role}_unknown_{i}.npy',unknown[i])
            manifests[role].append({'student_id':None,'aligned_rgb':str(path)})
    for role,rows in manifests.items():
        (out/f'{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    shutil.copyfile(args.known_video,out/'recognition_demo.mp4')
    metadata={'demo_identity':'DEMO-001','known_source_png':str(args.known_png.resolve()),
              'unknown_source_jsonl':str(args.unknown_sg2_jsonl.resolve()),'unknown_sources':sources,
              'known_video':str(args.known_video.resolve()),'known_video_sha256':hashlib.sha256(args.known_video.read_bytes()).hexdigest(),
              'gallery_digest':Gallery.load(gallery_path,model.profile).digest,
              'scope':'Demo protocol/math checks only. Synthetic brightness probes share a portrait with enrollment; repeated video frames are correlated. Unknown crops include masks. Not classroom accuracy or a 100% stranger guarantee.'}
    (out/'sources.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(out)


if __name__=='__main__':main()
