"""Warm ONNX Runtime embedding throughput, separate from full-pipeline timing."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from sg3_recognition.model import OnnxEmbedder,rgb_tensor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aligned-rgb',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=30)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    if not 1<=args.iterations<=10000 or not 1<=args.threads<=16:raise ValueError('Invalid benchmark limits')
    model=OnnxEmbedder(threads=args.threads)
    tensor=rgb_tensor(np.load(args.aligned_rgb,allow_pickle=False),model.profile)
    results=[]
    for batch in (1,2,4,8):
        tensors=np.repeat(tensor[None],batch,axis=0)
        for _ in range(5):model.embed(tensors)
        elapsed=[]
        for _ in range(args.iterations):
            start=time.perf_counter();model.embed(tensors);elapsed.append((time.perf_counter()-start)*1000)
        results.append({'batch':batch,'iterations':args.iterations,'mean_ms':float(np.mean(elapsed)),'p95_ms':float(np.percentile(elapsed,95)),'faces_per_second':1000*batch/float(np.mean(elapsed))})
    report={'backend':model.backend,'provider':model.provider,'model':model.profile,'threads':args.threads,
            'batches':results,'scope':'Warm ONNX Runtime embedding including L2 normalization. Excludes file load, JSON, IPC and other stages.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
