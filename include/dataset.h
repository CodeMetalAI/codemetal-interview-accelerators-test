#ifndef DATASET_H
#define DATASET_H

#include "types.h"

class DatasetGenerator {
public:
    // Simulates a realistic object detection backbone output (e.g., YOLO/SSD Anchor Boxes)
    static std::vector<BoundingBox> generate_anchor_boxes(size_t grid_size, size_t anchors_per_cell, int num_classes);
};

#endif // DATASET_H
