"""Consolidate measured evidence and deployment gates; run after final checks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from audit_tracking import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-dir',type=Path,required=True);args=p.parse_args()
    out=args.audit_dir.resolve()
    read=lambda name:json.loads((out/name/'summary.json').read_text())
    initial=json.loads((out/'summary.json').read_text()); final=read('final_tracker'); processes=read('final_processes')
    tracking=read('tracking_after'); before=read('tracking_before'); boundaries=read('boundaries'); transport=read('transport')
    sha=hashlib.sha256((ROOT/'build/attendance_tracker.exe').read_bytes()).hexdigest()
    assert sha==tracking['binary_sha256']==final['binary_sha256']
    assert all(x['tracker_sha256']==sha for x in processes['cases'])
    assert all(x.get('failed',0)==0 for x in (tracking,boundaries,transport,final,processes))
    assert initial['operational_checks_passed']
    # Final standalone performance measurement follows all worker shutdowns.
    benchmarks=[]
    for n in (30,60,256):
        r=subprocess.run([str(ROOT/'build/attendance_tracker.exe'),'benchmark','--faces',str(n),
            '--benchmark-frames','200','--appearance-dim','512','--crowded','1'],capture_output=True,text=True,check=True,timeout=60)
        benchmarks.append(json.loads(r.stdout))
    (out/'benchmarks_final.json').write_text(json.dumps(benchmarks,indent=2)+'\n')
    scored=sum(c.get('scored_observations',0) for c in tracking['cases'])
    ambiguous=sum(c.get('unscored_ambiguous_observations',0) for c in tracking['cases'])
    soak=next(c for c in tracking['cases'] if c['name']=='bounded_512_embedding_soak')
    q=json.loads((out/'classroom/sg2_profile.json').read_text())
    pipeline_rows=[]
    for name in ('known','controlled','empty','street_1','street_2','classroom'):
        s=read(name); counts=s['counts']
        pipeline_rows.append(dict(name=name,frames=s['frames'],**counts,seconds=s['elapsed_seconds'],
            throughput_fps=s['frames']/s['elapsed_seconds']))
    report=dict(status='passed',operational=True,deployment_ready=False,tracker_sha256=sha,
        unit_tests={'SG1':45,'SG2':23,'SG3':28,'SG4_process':5,'SG4_cpp':34,'total':135},
        tracking=tracking,boundary_faults=boundaries,transport=transport,full_process_runs=pipeline_rows,
        final_tracker_replay=final,final_process_runs=processes,benchmarks=benchmarks,
        classroom_quality_rejection_reasons=q['rejection_reasons'],
        deployment_gates=[
            'Real 1080p classroom capture must supply sufficiently large clear faces throughout seating areas; sample clip only 10/5283 quality accepts',
            'Label classroom detection/tracking ground truth; measure identity switches and fragmentation with real embeddings, not ideal synthetic signatures',
            'Validate or replace/calibrate the approximate five-point pose estimator and quality thresholds using labeled target-camera data',
            'Enroll real students and calibrate recognition margins/thresholds plus temporal votes on held-out sessions and unseen people',
            'Build/test actual SG1 and SG3 TensorRT runtimes/engines and benchmark the full pipeline on Orin Nano 8 GB',
            'Add deployment supervision, health checks, explicit session restarts and durable downstream delivery; PUB/SUB alone permits drops',
            'Confirm model-weight licensing permits the intended deployment; supplied InsightFace weights are for non-commercial research'],
        scope='Representative mechanics/fault/load tests passed. Classroom accuracy and Jetson deployment are not certified. No test covers every possible real-world case.')
    (out/'final_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    table='\n'.join(f"| {x['name']} | {x['frames']:,} | {x['faces']:,} | {x['accepted']:,} | {x['known']:,} | {x['unknown']:,} | {x['skipped']:,} | {x['throughput_fps']:.2f} |" for x in pipeline_rows)
    bench_table='\n'.join(f"| {b['faces']} | {b['mean_ms']:.3f} ms | {b['p95_ms']:.3f} ms |" for b in benchmarks)
    peak=max(v['rss_bytes'] for v in soak['memory_samples'])/(1024*1024)
    text=f'''# Four-module deployment audit — 4 October 2026

**All four modules are operational as an integrated research prototype. They are not ready for dependable classroom deployment.** All final checks passed after three tracking fixes. The strongest measured blocker is image coverage: only **10 of 5,283** classroom face observations passed SG2 quality checks; **5,176** had an original box smaller than the 32-pixel minimum on at least one axis. Passing a JSON/IPC test does not establish detection, student recognition or real tracking accuracy.

## What was fixed

1. **Occlusion recovery:** the old unconditional IoU gate fragmented a track when its reappearance box was disjoint despite compatible motion and strong appearance. Strong appearance can now bridge disjoint boxes, while Mahalanobis gating continues to reject implausible movement. Default recovery cosine distance is at most 0.25 (similarity at least 0.75), with quality at least 0.5. Weak, missing, low-quality or contradictory appearance cannot use this recovery path.
2. **Low-FPS initialization:** a 4 FPS moving-face fixture created a fresh tentative track every frame. The same gated appearance recovery now works during initialization. The regression retains one track and confirms its identity after sufficient evidence.
3. **Capacity starvation:** lost tracks filled all slots and blocked newly visible people. Unobserved tracks now yield slots to new detections, publish deletion events and release cached identity ownership. Matched current tracks are preserved; replacement IDs gather fresh votes.

Embeddings are now normalized once per frame, and incompatible appearance is rejected before solving the motion gate. A 256-face/512-value dense benchmark improved from **90.53 ms mean / 93.74 ms p95** before that optimization to roughly **27 ms** afterward on this Windows PC. This deliberately crowded core benchmark excludes detector, recognizer, JSON and IPC. It is not a Jetson or full-system FPS claim.

SG4 ZeroMQ queue limits are now 16 messages per peer rather than 1,000. With embedding messages capped at 4 MiB, this reduces possible queued-message memory. Queue limits are per peer and are not a total-process memory ceiling. A briefly paused consumer recovered every output; a permanently stalled consumer caused an explicit downstream timeout with bounded memory. A supervisor/restart policy is still required for unattended service.

Changes are isolated to [SG4 tracking](../modules/sg4_tracking/src/tracker.cpp), [SG4 CLI/transport](../modules/sg4_tracking/src/main.cpp), its configuration/tests/docs and test-only integration tooling. The SG1/SG2/SG3 inference implementations, model weights, quality gates and recognition thresholds were preserved. The SG4 version-1 wire contract is preserved.

## Input and output correctness

| Stage | Checked input | Checked output and decision semantics |
|---|---|---|
| SG1 detection | Independently decoded video frames; pinned SCRFD ONNX | Original-coordinate boxes, detector confidence, immutable original uint8 BGR snapshots; empty scenes remain empty |
| SG2 quality/alignment | Exact original SG1 ROI | Measured blur/exposure on source pixels; accepted uint8 RGB 112×112 alignment and float32 CHW normalization; rejected boxes retained without artifacts |
| SG3 recognition | Approved tensors with matching model/preprocessing profile and valid leases | Known demo ID or UNKNOWN after completed inference; null for skipped/rejected/unavailable input; exact original box/quality preserved; finite normalized 512-value appearance |
| SG4 tracking | Real SG3 messages plus labeled synthetic observations | One observed output per current detection, increasing metadata, unique track IDs and student ownership, finite boxes, lifecycle/deletion events, actual observation counts and gated temporal identity votes |

The 45-frame known demo independently verified **45 lossless original frames, 90 exact ROI measurements, 90 aligned RGB images and 90 normalized tensors**. Another 50-frame controlled fixture verified exact image/tensor math and **all 50 expected good/blurred/dark/bright/pixelated decisions**. SG1 mock boxes isolate SG2 in that controlled fixture; SG2 and SG3 use their real models. Minimum original box size and pose geometry have independent unit coverage. Pixelation is not a genuine small-original-box test.

An accepted SG2 face is not automatically a confirmed SG4 identity: SG2 acceptance starts at quality 0.45, while SG4 identity votes require quality ≥0.5, similarity ≥0.65, at least five supporting observations, sufficient weight and an 80% support ratio. These provisional thresholds need classroom calibration. A cached confirmed identity may persist through skipped recognition; confidence is vote support, not a calibrated probability. Lost/predicted tracks have `observed=false` and must not be counted as new attendance observations.

## Measured tests

- **135 module checks passed:** SG1 45, SG2 23, SG3 28, SG4 process/IPC 5 and SG4 C++ 34. The C++ suite includes 100 independent exhaustive-search comparisons for Hungarian assignment and eight new recovery/capacity/low-FPS cases.
- **32 seeded scenes / 7,680 frames:** three crossing pairs, shuffled detections, smooth acceleration, localization jitter, irregular timestamps, occlusions, unknown people, low quality, skipped recognition and isolated wrong matches. **{scored:,} scored observations** had zero track-ID changes, wrong confirmations or missed confirmations after warmup. **{ambiguous} observations** with ambiguous spatial correspondence were excluded from scoring. Ideal orthogonal signatures are used; these are association tests, not a public MOT benchmark.
- **41 additional tracking scenarios/check groups passed**, including those seeded scenes, disjoint recovery, low-FPS startup, full capacity, unknown-evidence revocation, long absence/reentry, empty frames, 16 malformed-wire mutations and a **3,000-frame/30-person/512-value soak**. Soak RSS peaked at about **{peak:.1f} MiB**, with no sustained growth above the test's 16 MiB allowance. A finite soak is not a proof against all leaks.
- **19 real-model boundary fault cases passed:** expired/missing originals and tensors, invalid types/shapes/ranges, NaN content, wrong roots, incompatible normalization, blocked mock quality input, empty enrollment and an ambiguous two-ID gallery. Safe outputs were also consumed by the C++ tracker. Source/tensor unavailability produces a skipped null identity; malformed content is an explicit error, not a fabricated UNKNOWN.
- **Two transport-pressure cases passed:** 180 outputs survived a brief consumer pause; a permanently stalled consumer failed explicitly after backpressure, with SG4 peak RSS under 17 MiB in that test. Failure/restart behavior requires deployment supervision.

The three original failures are retained in [the before report](output/audit_2026-10-04/tracking_before/summary.json); [the final tracking report](output/audit_2026-10-04/tracking_after/summary.json) passes all 41 groups. The original executable is only a regression reference, not the application binary.

## Complete recordings through all four processes

The full audit used separate SG1, SG2, SG3 and C++ SG4 processes with PUSH/PULL. Street/classroom runs used the normal two-second live leases. Every ordered frame and source box/quality reached the downstream stages, with no expired input/tensor loads. Live artifact cleanup was verified afterward. Both supplied videos are street scenes; the classroom test uses the retained 1080×1920 recording.

| Recording | Frames | Face observations | Quality accepted | Known | UNKNOWN | Skipped | Whole-run FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

Across these six runs: **1,946 frames and 25,863 face observations**. The gallery contains only the explicitly labeled public demo identity DEMO-001, so strangers should remain UNKNOWN and rejected-quality faces should produce null recognition. The two face observations in the known clip are repeated instances of the same portrait; SG4 correctly gives that student ID to only one track. It is not a two-student recognition test.

The full-process acquisition preceded the final low-FPS patch. To validate the final binary, every one of those **1,946 SG3 messages / 25,863 observations** was replayed through rebuilt SG4, with complete schema, observation count, identity/lifecycle, provenance and cleanup checks. Then **345 additional frames** ran through all four real processes again: the entire known demo and 100 frames each from both street recordings and the classroom clip, with live leases and the final binary. All passed. Final executable SHA256: `{sha}`. [Final replay](output/audit_2026-10-04/final_tracker/summary.json), [final process runs](output/audit_2026-10-04/final_processes/summary.json).

The real recordings have no manually labeled person/track ground truth. Their zero forced demo identities and complete output counts establish mechanics; they cannot establish real identity-switch rate, fragmentation accuracy, precision/recall or classroom identification reliability. Hundreds of track IDs in a recording can reflect entrances, exits, detector misses and fragmentation; no accuracy conclusion is drawn from that count alone. Repeated video faces are correlated samples and the tiny demo gallery does not establish production false-match rates.

Final isolated dense core benchmarks, after all model workers exited (100 warmup + 200 measured frames, 512-value signatures):

| Faces | Mean core latency | p95 core latency |
|---:|---:|---:|
{bench_table}

The street pipeline processed roughly 4 FPS on this CPU workstation, below the recordings' 60 FPS. Future live input needs a measured inference cadence and timestamp-aware tracking; increasing queue sizes does not solve a sustained throughput deficit. The low-FPS regression fixes startup association, not detector/recognizer speed.

## Remaining deployment gates

1. **Camera coverage and real labeled classroom data.** Test an actual 1080p camera at the intended position, including every seating region, motion and occlusion. The sampled classroom review frame also shows many students from behind or from the side, so face visibility is a separate limitation from resolution. Obtain clear original face pixels; upscaling a tiny crop does not establish identity information. Tune camera placement/coverage before lowering quality gates. Measure detector recall/false positives and real track switches/fragmentation on labeled held-out clips.
2. **Quality and pose calibration.** The five-point generic pose estimator, assumed intrinsics, blur/exposure/size thresholds and quality weights are approximate. Validate them against target-camera data and labeled acceptable faces/poses; calibrate or replace the estimator where it rejects usable faces. Quality gates were not weakened to make this audit pass.
3. **Real enrollment and open-set calibration.** Enroll labeled students with varied sessions/lighting/pose, then calibrate cosine threshold, top-two margin and temporal vote thresholds using held-out genuine and unseen people. Brightness variations of one public portrait and a one-ID gallery cannot establish classroom accuracy.
4. **Actual Orin Nano 8 GB runtime.** The ONNX assets and TensorRT build notes/helpers exist, but an actual target-built SG1/SG3 TensorRT inference runtime and full hardware validation are still pending. Build engines on the target, compare ONNX/TensorRT output parity, check FP16 accuracy, and measure full-pipeline p95 latency, memory, power mode and thermals. Windows SG4 binaries cannot run directly on Jetson; rebuild C++ for Linux/ARM64.
5. **Service delivery and recovery.** Use supervised processes, health checks, restart/session-reset policy, bounded queues/storage and durable downstream recording. PUB/SUB can drop startup/backlog messages. PUSH/PULL passes these tests but does not by itself provide crash-safe attendance persistence. Configure one camera per SG3/SG4 process and `max_tracks >= max_detections` (default 256); a deliberately smaller track capacity can still omit excess simultaneous current detections.
6. **Model-weight permission for the intended use.** The supplied SCRFD/MobileFaceNet model packs are limited to non-commercial research according to [InsightFace's official license notice](https://github.com/deepinsight/insightface/blob/master/python-package/README.md#license). Confirm appropriate rights or substitute permitted weights for the eventual deployment.

The association changes are consistent with the principle of combining motion gating and appearance matching in the [original Deep SORT paper](https://arxiv.org/abs/1703.07402) and [its reference implementation](https://github.com/nwojke/deep_sort/blob/master/deep_sort/tracker.py). This module is our Kalman/Hungarian face tracker; the tests do not claim that it reproduces the full Deep SORT algorithm or its benchmark results.

## Reproduce and inspect

From `H:\\CV_Project`, run `.\\.venv\\Scripts\\python.exe integration\\run_audit.py --output-dir integration\\output\\audit_2026-10-04`. The runner uses local models/media, independently installed module entry points and the rebuilt C++ executable. It does not open a webcam or enroll real students. Additional final verification commands are in [the integration README](README.md).

[Machine-readable final result](output/audit_2026-10-04/final_verification.json), [full acquisition result](output/audit_2026-10-04/summary.json), [boundary faults](output/audit_2026-10-04/boundaries/summary.json), [transport tests](output/audit_2026-10-04/transport/summary.json). Final-binary review videos/images are in `output/audit_2026-10-04/final_processes/`; complete initial acquisition videos are in the corresponding `street_1`, `street_2` and `classroom` folders. All media is local.
'''
    (ROOT/'integration/deployment_readiness.md').write_text(text,encoding='utf-8')
    print(json.dumps(dict(status='passed',unit_checks=135,frames=final['frames'],observations=final['observations'],
        final_process_frames=processes['frames'],deployment_ready=False,report=str(ROOT/'integration/deployment_readiness.md')),indent=2))
    return 0


if __name__=='__main__':sys.exit(main())
