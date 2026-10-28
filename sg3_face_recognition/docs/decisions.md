# SG-3 fact check and implementation decisions — 4 October 2026

The supplied `H:\SG3.txt` is a project specification, not proof of model accuracy, licensing or target-hardware speed. The implementation uses the following checked corrections.

| Specification point | Checked interpretation and implemented choice |
|---|---|
| ArcFace / AdaFace / MobileFaceNet | Loss/training methods and backbone names do not define one interchangeable input contract. Inspect the actual export. A compact official MobileFaceNet checkpoint emits 512 values and uses 112×112 RGB normalization compatible with SG-2. |
| Cosine “similarity distance” | Cosine similarity is a dot product of unit vectors in [−1,1]; higher means closer. Cosine distance is `1−similarity`, with the opposite ordering. SG-3 thresholds similarity. |
| Lightweight vector store | SQLite transactions persist explicit labels and sample embeddings safely. A bounded, normalized centroid matrix enables exact vectorized matching at classroom scale; an approximate vector index is unnecessary here. |
| Strict threshold | Add a configurable top-two identity margin to reject ambiguous lookalikes. Both thresholds remain provisional until calibrated on classroom enrollment and disjoint unknown/known probes. |
| 100% stranger rejection | A zero-error finite sample is an observation, not a universal guarantee. Measure FPIR/FNIR, report sample-size uncertainty, and keep held-out validation separate from calibration. |
| PyTorch → ONNX | The chosen checkpoint is already ONNX. Re-exporting an identical model through PyTorch adds risk without benefit. Correct its exported batch annotations and verify unchanged operations/weights and batch equivalence. |
| FP32 “wastes” memory / FP16 multiplies FPS | FP32 is a useful numerical baseline. FP16 may improve target GPU throughput/memory, but actual gains depend on kernels, transfers, batches and the rest of the pipeline. Recheck similarity/threshold decisions after precision changes. |
| TensorRT engine | Compile on the actual Jetson with compatible JetPack/TensorRT, record versions/profiles, and test engine output. Strongly typed releases may require converting the graph precision rather than passing the older `--fp16` flag. |
| Every accepted ROI before next frame | This is a measured system throughput/queue-age requirement, not an architectural guarantee. Batch eligible faces, preload within a memory cap, keep skipped boxes, profile actual workloads and bound queues/leases. |
| `bbox`, `quality_score`, `id_match` | Preserve the existing strict C++ SG-4 wire names: `bbox`, `quality`, `student_id`, `similarity`. Forward rejected boxes too so filtering does not erase tracking observations. |

The model is pinned to InsightFace's official `buffalo_sc` v0.7 release. Raw SHA-256: `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f`; prepared SHA-256: `99f07803db1a1467b78a544edd7e4667d0a842cfa36a87a2f8dac8e7cc256363`. Ninety-nine activation/input/output batch annotations were changed; graph nodes and parameter tensors were retained. Pretrained weights are non-commercial research only, independently of the upstream MIT code license. Deployment outside that scope needs suitable rights or replacement weights and re-enrollment. [Official license](https://github.com/deepinsight/insightface/blob/master/python-package/README.md#license), [official release](https://github.com/deepinsight/insightface/releases/tag/v0.7).

The official adapter demonstrates RGB channel swapping, 127.5 normalization for this graph family and cosine comparison. The exported model itself confirms the input/output dimensions. [InsightFace v0.7 ONNX adapter](https://github.com/deepinsight/insightface/blob/v0.7/python-package/insightface/model_zoo/arcface_onnx.py), [model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md).

OpenCV publishes different cosine thresholds for SFace on different benchmark datasets; those values cannot simply be transferred to MobileFaceNet or a new classroom gallery. NIST's 1:N evaluation defines identification error rates at chosen operating thresholds. We use that distinction when reporting finite known/unknown tests. [OpenCV recognition thresholds](https://docs.opencv.org/4.12.0/d0/dd4/tutorial_dnn_face.html), [NIST 1:N identification](https://pages.nist.gov/frvt/html/frvt1N.html).

NVIDIA documents explicit dynamic-shape profiles and TensorRT benchmark/engine controls. The SG-3 helper prepares a batch-1..8 plan; it does not validate GPU execution here. [NVIDIA TensorRT benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html).

SFace and AdaFace remain possible replacement candidates to compare using actual classroom data. No claim is made that the compact baseline is the most accurate model for that future camera. The replaceable preprocessing profile, model fingerprint, enrollment contract and calibration report make that comparison explicit rather than silently mixing embeddings.
