"""Calibration-only experiment: keep enrollment views alongside the centroid."""
import json
from pathlib import Path
import sqlite3
import numpy as np
from benchmarks.lfw_recognition import evaluate
from sg3_recognition.gallery import Gallery

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'benchmarks/output/lfw'


class ViewGallery:
    def __init__(self,gallery,path):
        self.ids = gallery.ids
        self.gallery = gallery
        with sqlite3.connect(path) as db:
            rows = db.execute('SELECT student_id,embedding FROM samples ORDER BY student_id,sample_id').fetchall()
        self.views = {person:np.stack([np.frombuffer(blob,'<f4') for student,blob in rows if student==person]) for person in self.ids}

    def match(self,vectors,threshold,margin):
        scores = np.asarray([np.maximum(vectors@self.gallery.vectors[i],np.max(vectors@self.views[person].T,axis=1)) for i,person in enumerate(self.ids)]).T
        results = []
        for row in scores:
            order = np.argsort(-row,kind='stable')
            first,second = float(row[order[0]]),float(row[order[1]])
            reason = 'below_threshold' if first<threshold else 'ambiguous' if first-second<margin else 'matched'
            results.append(dict(student_id=self.ids[order[0]] if reason=='matched' else 'UNKNOWN',cosine=first,runner_up=second,margin=first-second,reason=reason))
        return results


if __name__=='__main__':
    source = json.loads((DIRECTORY/'features.json').read_text())
    samples = json.loads((DIRECTORY/'split.json').read_text())['samples']['calibration']
    with np.load(DIRECTORY/'features.npz',allow_pickle=False) as archive:
        vectors = {name:archive[name] for name in archive.files}
    database = DIRECTORY/'calibration-3ref.sqlite'
    gallery = Gallery.load(database,source['contract']['model'])
    result = evaluate(samples,source['records'],vectors,ViewGallery(gallery,database))
    result['strategy'] = 'centroid_and_enrollment_views'
    (DIRECTORY/'template_calibration.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='decisions'},indent=2))
