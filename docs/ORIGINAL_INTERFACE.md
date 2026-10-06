# Project 1: Automatic Class Attendance Monitoring
## Integration & Interface Control Document (ICD)

**Objective:** This document establishes the communication standards, data interfaces, and development protocols for all Sub-Groups (SG-1 through SG-6). 

**Core Principle:** *Strict Modularity.* No group should be blocked waiting for another group to finish their module. Every downstream group must develop against standardized mock inputs based on the interfaces defined below. Internal algorithms may change at any time, provided the agreed interface remains compatible.

---

### 1. System Architecture & Communication Protocol
To maximize performance on the Jetson Orin Nano 8GB and allow multi-language development (e.g., Python for deep learning, C++ for tracking math), we will use **Decoupled Inter-Process Communication (IPC)**.

*   **Protocol:** ZeroMQ (ZMQ) Publisher/Subscriber pattern.
*   **Data Format:** JSON strings over ZMQ. 
*   **Why?** This allows SG-1/SG-3 to run heavy neural networks on the Jetson GPU in Python, while SG-4/SG-5 can run lightweight, highly optimized tracking and logic on the CPU in C++ or Python without breaking compatibility.

---

### 2. General Development Instructions (For All Groups)
1.  **Build a Mock Publisher First:** Before writing your actual algorithm, write a simple script that outputs fake JSON data matching your group's output schema. 
2.  **Test with Mock Subscribers:** Downstream groups will subscribe to your mock data to build their modules independently. 
3.  **Hardware Budgeting:** Keep the target hardware in mind. The Jetson has an 8GB shared memory pool. If your module is not a deep learning model, optimize it to run efficiently on the CPU.

---

### 3. Group-Specific Instructions & Interfaces

#### SG-1 & SG-2: Detection, Quality & Alignment
*   **Role:** Handle the raw camera frame, detect all faces, assess quality (blur, lighting), and align usable faces.
*   **Output:** Normalized face crops and quality metrics passed to SG-3. 
*   **Instruction:** Focus on robustness under classroom scale and lighting. Reject poor-quality faces early so SG-3 doesn't waste compute power on unidentifiable data.

#### SG-3: Student Face Recognition
*   **Role:** Compare normalized faces against the enrolled database. Handle open-set rejection (identifying unknowns).
*   **Instruction:** You must output a structured JSON array of every detected face in the current frame. Publish this to a specific ZMQ port (e.g., `tcp://127.0.0.1:5555`).
*   **Output Schema (SG-3 -> SG-4):**
    ```json
    {
      "frame_id": 1042,
      "timestamp": 1696359012.45,
      "detections": [
        {
          "bbox": [150, 80, 200, 250], 
          "quality_score": 0.85, 
          "id_match": "NUST-12345", 
          "similarity": 0.92 
        },
        {
          "bbox": [600, 90, 180, 230],
          "quality_score": 0.45,
          "id_match": "Unknown",
          "similarity": 0.30
        }
      ]
    }
    ```

#### SG-4: Multi-Person Tracking & Identity Association
*   **Role:** Maintain temporal continuity. Use a Kalman filter for motion prediction and Hungarian matching for data association. Accumulate identity votes over time to confirm a student's ID.
*   **Instruction:** Subscribe to SG-3's ZMQ port. While waiting for SG-3, build a mock Python script that generates the JSON above. Publish your final confirmed tracks to a new ZMQ port (e.g., `tcp://127.0.0.1:5556`).
*   **Output Schema (SG-4 -> SG-5):**
    ```json
    {
      "frame_id": 1042,
      "active_tracks": [
        {
          "track_id": 5,
          "student_id": "NUST-12345",
          "confidence": 0.89,
          "frames_seen": 45
        },
        {
          "track_id": 6,
          "student_id": "Unknown",
          "confidence": 0.0,
          "frames_seen": 12
        }
      ]
    }
    ```

#### SG-5: Attendance Decision & Validation
*   **Role:** Fuse the persistent track data from SG-4 into a final daily attendance record (Present/Absent).
*   **Instruction:** Subscribe to SG-4's ZMQ port. Build your logic to handle edge cases (e.g., a student walks in, leaves for 10 minutes, and comes back). Determine how many `frames_seen` or what `confidence` threshold constitutes a definitive "Present" mark. 
*   **Output:** The final database update or CSV export containing the attendance record.

#### SG-6: Embedded Deployment & System Integration
*   **Role:** Oversee the final Jetson Orin Nano deployment. 
*   **Instruction:** You are responsible for assigning and managing the ZMQ network ports. Work with all groups to profile their CPU/GPU usage and memory footprint. Ensure the camera pipeline feeds SG-1 efficiently.
