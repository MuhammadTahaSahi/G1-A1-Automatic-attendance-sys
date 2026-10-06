# SEECS CV Face-Off 2026 — Automatic Class Attendance Monitoring[cite: 1, 9]

**Course:** CS-477 Computer Vision — Semester Project[cite: 1, 9]  
**Target Platform:** NVIDIA Jetson Orin Nano 8GB[cite: 4, 9]  

## Objective
Build one embedded system that watches a classroom through a camera and produces an attendance record: which enrolled students were present, with the evidence behind each decision[cite: 5, 9]. 

The end goal is not six separate demos that each work on their own laptop[cite: 9]. It is a single camera-to-attendance pipeline running on the Jetson[cite: 9]. Each subgroup's work counts only when it plugs into its neighbours through the agreed interfaces[cite: 9].

## Architecture & Data Flow

The system operates as a sequential pipeline with asynchronous components[cite: 5]:

`Camera → Face Detection → Quality/Alignment → Recognition → Tracking/Identity Association → Attendance Decision → Attendance Record`[cite: 5]

**Key Architectural Details:**
* **Asynchronous Tracking (SG-4):** SG-4 tracks faces using SG-1's detection geometry on every processed frame[cite: 9]. SG-3 identity evidence gets attached to those tracks whenever recognition results arrive[cite: 9]. Tracking does not wait for recognition to finish[cite: 9].
* **Shared Runtime (SG-6):** SG-6 cuts across every stage[cite: 9]. It owns the shared runtime, the Jetson environment, camera capture, wiring the modules together, and profiling[cite: 6, 9]. 

*See `documentation/architecture.md` for the full data flow[cite: 9].*

## Subgroups & Modules

The repository is structured into distinct modules for each subgroup to prevent conflicts and maintain clear ownership[cite: 2].

| Subgroup | Responsibility | Module Directory | Inputs / Outputs |
| :--- | :--- | :--- | :--- |
| **SG-1** | Classroom Face Detection[cite: 5, 9] | `module_sg1_detection/`[cite: 2, 9] | **In:** Camera frame <br> **Out:** Face bounding boxes & confidence[cite: 5] |
| **SG-2** | Face Quality, Alignment & Preprocessing[cite: 5, 9] | `module_sg2_quality_alignment/`[cite: 2, 9] | **In:** Bounding boxes <br> **Out:** Normalized/cropped face ROI[cite: 5] |
| **SG-3** | Student Face Recognition[cite: 5] | `module_sg3_recognition/`[cite: 2] | **In:** Face ROI <br> **Out:** Identity ID & embeddings[cite: 5] |
| **SG-4** | Multi-Person Tracking & Identity Association[cite: 5] | `module_sg4_tracking/`[cite: 2] | **In:** Box geometry & Identity evidence <br> **Out:** Persistent Track IDs[cite: 5, 9] |
| **SG-5** | Attendance Decision & Validation[cite: 5] | `module_sg5_decision/`[cite: 2] | **In:** Track IDs & temporal evidence <br> **Out:** Attendance log/decision[cite: 5] |
| **SG-6** | Embedded Deployment & System Integration[cite: 6] | `module_sg6_integration/`[cite: 2] | **In:** All module components <br> **Out:** Live integrated Jetson deployment[cite: 6, 9] |

## Getting Started

### 1. Environment Setup
The system target is the NVIDIA Jetson Orin Nano[cite: 4, 9]. Ensure you are using the shared Jetson deployment configuration maintained by SG-6[cite: 6]. 
* Clone the repository[cite: 2].
* Refer to `module_sg6_integration/README.md` for specific CUDA, PyTorch, and environment dependencies[cite: 2, 6].

### 2. Module Execution & Reproducibility
Each subgroup module directory contains its own `README.md` detailing[cite: 2]:
* Setup and run steps[cite: 2].
* Required dependencies and test data[cite: 2].
* Input/Output interface schemas[cite: 2].
* Current module limitations[cite: 2].

Downstream modules (SG-4, SG-5) utilize mock or synthetic input data streams to allow independent testing without waiting for upstream execution[cite: 5].

## Contribution & Project Management

This project strictly enforces standard GitHub collaboration practices[cite: 1, 2].

* **Branching Strategy:** The `main` branch serves as the stable integration structure[cite: 2]. All week-to-week experimental tasks, parameter variations, and feature implementations must occur on isolated subgroup/feature branches[cite: 1, 2].
* **Commit Discipline:** Maintain meaningful incremental commits[cite: 2]. Single end-of-week code dumps are not permitted[cite: 2].
* **Task Tracking:** All tasks must be logged on the shared GitHub Project board using a Team Planning/Board-style template[cite: 2]. Tasks must be labeled by week and subgroup (e.g., `W5 | SG1 | Compare detection configurations`)[cite: 3].
* **Task Lifecycle:** Tasks move sequentially through `Backlog/To Do` $\rightarrow$ `In Progress` $\rightarrow$ `Review/Blocked` $\rightarrow$ `Done`[cite: 2, 3]. Tasks are only marked `Done` when verifiable code, experiments, or documentation are committed[cite: 3].
