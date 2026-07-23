# Code Metal's take home test for Accelerators team

Welcome to the Code Metal's take-home assignment for Accelerators team. This assessment evaluates your proficiency in low-level profiling, algorithmic refactoring, memory layout engineering, and hardware-accelerated computing (SIMD / GPU Offloading).

* * *

### 1\. Problem Statement & Architecture

In production object detection frameworks (e.g., YOLO, SSD, or Radar tracking pipelines), **Non-Maximum Suppression (NMS)** is an extreme computational bottleneck. After a neural network outputs thousands of bounding boxes, NMS filters out overlapping boxes by sorting confidence scores and calculating **Intersection over Union (IoU)**.

The current codebase establishes a mathematically sound, naive O(N²) baseline using an **Array of Structures (AoS)** design pattern. Running at standard MS COCO scaling (~37,000 anchor boxes), this implementation has a high latency (~470 ms on Apple M3 Max).

Your engineering goal is to profile this application, identify memory/compute boundaries, and develop accelerated variations that achieve maximum execution throughput on your target hardware.

* * *

### 2\. Directory Layout

The repository is organized into a modular configuration:

text

    nms_pipeline/
    ├── CMakeLists.txt         # Project orchestration file
    ├── README.md              # Documentation and execution guide
    ├── include/               # Modular headers
    │   ├── allocator.h        # Aligned memory primitives (AVX/Neon safe)
    │   ├── dataset.h          # Anchor box synthetic data engine
    │   ├── nms_baseline.h     # Naive O(N^2) serial CPU interface
    │   └── types.h            # Data structure layouts (AoS vs SoA)
    └── src/                   # Target source implementations
        ├── dataset.cpp
        ├── main.cpp           # Entry point and performance benchmark testbed
        └── nms_baseline.cpp

* * *

### 3\. Project Constraints & Requirements

1.  **Compilation**: The source code must build out-of-the-box using **CMake (>= 3.16)** on a commodity Linux or macOS environment using GCC, Clang, or AppleClang.
2.  **Deterministic Correctness**: Your accelerated versions must return identical bounding box selections to the baseline code. The execution harness contains an integrated verification utility (`verify_results`) that checks your index sets against the baseline.
3.  **No External Libraries**: You may not swap in third-party tensor libraries (e.g., OpenCV, PyTorch, Eigen, or libnativenms). You are expected to write the underlying logic using language primitives, compiler intrinsics, or hardware runtime frameworks.

* * *

### 4\. Build and Execution Instructions

To build the native baseline project, open your terminal and run:


    # Create build directory
    mkdir build && cd build
    
    # Configure build with performance release parameters
    cmake -DCMAKE_BUILD_TYPE=Release ..
    
    # Compile the target binary
    cmake --build . --config Release
    
    # Execute performance benchmark
    ./bin/nms_pipeline_bench
  
**NOTE**: The code has been tested on 1) MacOS Sequoia, running on Apple M3 Max and 2) Ubuntu-24.04 running on AMD EPYC 9575F 64-Core Processor. It should work on other hardware devices running MacOS/Linux. Moreover, the code has not been tested on Windows. If you find any issues in the code, please fix them before proceeding.

* * *

### 5\. Evaluation Criteria & Matrix

Submissions are graded objectively based on architectural and optimization awareness, execution speed, and software engineering safety. There is no single correct answer - the test is designed to be open ended. So feel free to consider any appropriate and accessible hardware (CPUs, GPUs, FPGAs, etc.) to accelerate the given type of code. Also, feel free to rewrite the code into any hardware-specific language of choice (CUDA, OpenCL, OpenMP, etc.)

* * *

### 6\. Submission Deliverables

Please create a new private repository for your solution and share it with us when the assignment is complete.

Your final submission must contain the modified code repository alongside a brief **Engineering Report** (`REPORT.md` or PDF) covering:

*   **Host Hardware Specifications**: Detailed profile of your benchmarking station (CPU architecture, SIMD vector flags available, L1/L2/L3 cache capacities, GPU model if applicable).
*   **Performance Analysis Matrix**: A comprehensive benchmark table detailing:
    *   Absolute runtime duration (milliseconds).
    *   Effective Speedup Factor (X-fold improvement vs. Baseline).
    *   System efficiency metrics (e.g., memory bandwidth consumption, hardware utilization).
*   **Architectural Reflection**: A concise commentary describing your design choices, memory optimization methodologies, and how you broke through specific hardware constraints.

Please add the following users as read-only collaborators to your solution repository:

`nhasabnic`
`MattFry93`
`basurahombre`
`rdmarsh2`

Only add collaborators when you are ready for us to review the submission, and please notify us that you are done at the following email address: niranjan@codemetal.ai

* * *

### 7\. Use of AI

You are free to use AI models with this test. However, we would like the report to mention how AI was used, specific prompts being used, and what was your experience using it. Although, we are okay with the use of AI, We will definitely give more credit to if AI is not used.
