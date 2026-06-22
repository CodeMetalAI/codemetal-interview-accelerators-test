#ifndef NMS_BASELINE_H
#define NMS_BASELINE_H

#include "types.h"

class NMSBaseline {
public:
    // Naive O(N^2) reference CPU implementation
    static std::vector<BoundingBox> run(const std::vector<BoundingBox>& boxes, float iou_threshold);
};

#endif // NMS_BASELINE_H
