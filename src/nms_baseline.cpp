#include "nms_baseline.h"
#include <algorithm>
#include <cmath>

inline float compute_iou_baseline(const BoundingBox& a, const BoundingBox& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);

    float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    
    return intersection / (area_a + area_b - intersection + 1e-6f);
}

std::vector<BoundingBox> NMSBaseline::run(const std::vector<BoundingBox>& boxes, float iou_threshold) {
    if (boxes.empty()) return {};

    // Step 1: Sort by confidence scores descending
    std::vector<BoundingBox> sorted_boxes = boxes;
    std::sort(sorted_boxes.begin(), sorted_boxes.end(), [](const BoundingBox& a, const BoundingBox& b) {
        return a.score > b.score;
    });

    std::vector<BoundingBox> keep;
    std::vector<bool> suppressed(sorted_boxes.size(), false);

    // Step 2: Dense multi-class suppression loop
    for (size_t i = 0; i < sorted_boxes.size(); ++i) {
        if (suppressed[i]) continue;

        keep.push_back(sorted_boxes[i]);

        for (size_t j = i + 1; j < sorted_boxes.size(); ++j) {
            if (suppressed[j]) continue;

            // Compute IoU only if bounding boxes belong to the same target class
            if (sorted_boxes[i].class_id == sorted_boxes[j].class_id) {
                if (compute_iou_baseline(sorted_boxes[i], sorted_boxes[j]) > iou_threshold) {
                    suppressed[j] = true;
                }
            }
        }
    }
    return keep;
}
