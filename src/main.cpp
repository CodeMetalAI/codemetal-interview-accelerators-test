#include "types.h"
#include "dataset.h"
#include "nms_baseline.h"
#include "allocator.h"
#include <iostream>
#include <chrono>
#include <cassert>
#include <set>

// Verification utility to confirm candidate optimizations maintain strict parity
bool verify_results(const std::vector<BoundingBox>& gold, const std::vector<BoundingBox>& test) {
    if (gold.size() != test.size()) return false;
    std::set<int> gold_indices, test_indices;
    for (const auto& b : gold) gold_indices.insert(b.index);
    for (const auto& b : test) test_indices.insert(b.index);
    return gold_indices == test_indices;
}

int main() {
    const size_t GRID_SIZE = 64;         // Exposes 64x64 spatial cells
    const size_t ANCHORS_PER_CELL = 9;   // Total boxes = 64 * 64 * 9 = 36,864 boxes
    const int NUM_CLASSES = 80;          // Scaled to match MS COCO evaluation standards
    const float IOU_THRESHOLD = 0.45f;

    std::cout << "============== HIGH PERFORMANCE NMS BENCHMARK ==============" << std::endl;
    std::cout << "[INFO] Initializing synthetic neural network tensor outputs..." << std::endl;
    
    auto raw_boxes = DatasetGenerator::generate_anchor_boxes(GRID_SIZE, ANCHORS_PER_CELL, NUM_CLASSES);
    std::cout << "[INFO] Total Bounding Boxes generated: " << raw_boxes.size() << std::endl;

    // --- Baseline Profiling Run ---
    std::cout << "\n[PROFILING] Executing AoS Baseline CPU Implementation..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();
    auto gold_standard = NMSBaseline::run(raw_boxes, IOU_THRESHOLD);
    auto end_time = std::chrono::high_resolution_clock::now();
    
    std::chrono::duration<double, std::milli> baseline_duration = end_time - start_time;
    std::cout << "[RESULT] Baseline Runtime: " << baseline_duration.count() << " ms" << std::endl;
    std::cout << "[RESULT] Retained Post-Suppression Boxes: " << gold_standard.size() << std::endl;

    // =========================================================================
    // CANDIDATE CHALLENGE SECTION
    // =========================================================================
    // Add your optimization routines below.
    // Ensure you assert accuracy parity via verify_results().
    //
    // Example Target Implementations to build:
    // 1. std::vector<BoundingBox> nms_optimized(const BoundingBoxSoA& boxes, float thresh);
    // =========================================================================

    std::cout << "\n======================== END OF RUN ========================" << std::endl;
    return 0;
}
