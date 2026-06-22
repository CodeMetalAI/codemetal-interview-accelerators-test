#ifndef TYPES_H
#define TYPES_H

#include <vector>
#include <memory>

// Array of Structures (AoS) - Traditional layout, poor for SIMD caching
struct BoundingBox {
    float x1, y1, x2, y2;
    float score;
    int class_id;
    int index;
};

// Structure of Arrays (SoA) - High-utility layout for vectorization and GPU memory coalescing
struct BoundingBoxSoA {
    size_t capacity = 0;
    size_t size = 0;
    
    // Aligned raw pointers for SIMD/GPU operations
    float* x1 = nullptr;
    float* y1 = nullptr;
    float* x2 = nullptr;
    float* y2 = nullptr;
    float* score = nullptr;
    int* class_id = nullptr;
    int* index = nullptr;

    void allocate(size_t n);
    void free();
    void copy_from_aos(const std::vector<BoundingBox>& aos_boxes);
};

#endif // TYPES_H
