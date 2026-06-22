#include "dataset.h"
#include <random>
#include <cmath>

// Helper function to handle cross-platform aligned memory allocation
static void* allocate_aligned(size_t size, size_t alignment) {
    void* ptr = nullptr;
#if defined(_MSC_VER)
    ptr = _aligned_malloc(size, alignment);
#elif defined(__APPLE__) || defined(__MACH__)
    if (posix_memalign(&ptr, alignment, size) != 0) {
        ptr = nullptr;
    }
#else
    if (posix_memalign(&ptr, alignment, size) != 0) {
        ptr = nullptr;
    }
#endif
    return ptr;
}

// Helper function to handle cross-platform aligned memory deallocation
static void free_aligned(void* ptr) {
    if (!ptr) return;
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void BoundingBoxSoA::allocate(size_t n) {
    free();
    capacity = n;
    size = n;
    // 64-byte alignment ensures safety for AVX-512 or modern GPU cache lines
    x1 = static_cast<float*>(allocate_aligned(n * sizeof(float), 64));
    y1 = static_cast<float*>(allocate_aligned(n * sizeof(float), 64));
    x2 = static_cast<float*>(allocate_aligned(n * sizeof(float), 64));
    y2 = static_cast<float*>(allocate_aligned(n * sizeof(float), 64));
    score = static_cast<float*>(allocate_aligned(n * sizeof(float), 64));
    class_id = static_cast<int*>(allocate_aligned(n * sizeof(int), 64));
    index = static_cast<int*>(allocate_aligned(n * sizeof(int), 64));
}

void BoundingBoxSoA::free() {
    if (x1) { free_aligned(x1); free_aligned(y1); free_aligned(x2); free_aligned(y2); free_aligned(score); free_aligned(class_id); free_aligned(index); }
    x1 = y1 = x2 = y2 = score = nullptr;
    class_id = index = nullptr;
    capacity = 0;
    size = 0;
}

void BoundingBoxSoA::copy_from_aos(const std::vector<BoundingBox>& aos_boxes) {
    allocate(aos_boxes.size());
    for (size_t i = 0; i < aos_boxes.size(); ++i) {
        x1[i] = aos_boxes[i].x1;
        y1[i] = aos_boxes[i].y1;
        x2[i] = aos_boxes[i].x2;
        y2[i] = aos_boxes[i].y2;
        score[i] = aos_boxes[i].score;
        class_id[i] = aos_boxes[i].class_id;
        index[i] = aos_boxes[i].index;
    }
}

std::vector<BoundingBox> DatasetGenerator::generate_anchor_boxes(size_t grid_size, size_t anchors_per_cell, int num_classes) {
    std::vector<BoundingBox> boxes;
    boxes.reserve(grid_size * grid_size * anchors_per_cell);

    std::mt19937 rng(1337); // Static seed for cross-candidate evaluation consistency
    std::uniform_real_distribution<float> score_dist(0.05f, 0.99f);
    std::uniform_int_distribution<int> class_dist(0, num_classes - 1);
    std::uniform_real_distribution<float> offset_dist(-15.0f, 15.0f);

    float cell_size = 800.0f / static_cast<float>(grid_size);
    int idx = 0;

    for (size_t g_y = 0; g_y < grid_size; ++g_y) {
        for (size_t g_x = 0; g_x < grid_size; ++g_x) {
            float cx = g_x * cell_size + cell_size / 2.0f;
            float cy = g_y * cell_size + cell_size / 2.0f;

            for (size_t a = 0; a < anchors_per_cell; ++a) {
                float base_w = cell_size * (a + 1) * 0.5f;
                float base_h = cell_size * (a + 1) * 0.5f;

                // Induce spatial variance and overlap noise
                float w = base_w + offset_dist(rng);
                float h = base_h + offset_dist(rng);
                float x = cx + offset_dist(rng);
                float y = cy + offset_dist(rng);

                BoundingBox box;
                box.x1 = x - w / 2.0f;
                box.y1 = y - h / 2.0f;
                box.x2 = x + w / 2.0f;
                box.y2 = y + h / 2.0f;
                box.score = score_dist(rng);
                box.class_id = class_dist(rng);
                box.index = idx++;

                boxes.push_back(box);
            }
        }
    }
    return boxes;
}
