"""Convert real local image cases/supplied boxes to an archived V1 replay."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from adapter import source_message

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cases',type=Path,required=True);p.add_argument('--input-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);provenance=[]
with (a.output_dir/'sg1.jsonl').open('w',encoding='utf-8') as out:
    for i,case in enumerate(json.loads(a.cases.read_text(encoding='utf-8'))):
        src=(a.input_root/case['input']).resolve();im=cv2.imread(str(src))
        if im is None:raise ValueError('Unreadable real input '+str(src))
        m=source_message(im,case['faces'],i,a.output_dir/'frames'/f'{i:06d}.npy',stream='sg2-real-saved-inputs')
        out.write(json.dumps(m,allow_nan=False)+'\n')
        provenance.append({'case':case['id'],'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'kind':case.get('kind'),'faces':len(case['faces'])})
(a.output_dir/'source.json').write_text(json.dumps({'scope':'Real supplied images and precomputed YuNet SG1-style boxes; no new SG1 detector execution. Controls may be derived/correlated; this is not independent accuracy.','inputs':provenance},indent=2),encoding='utf-8')
