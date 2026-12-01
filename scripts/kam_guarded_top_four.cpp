#include <cmath>
#include <cstdint>

extern "C" int select_four_of_sixty_four(const float* scores, std::int64_t* indices, std::int64_t rows) {
    constexpr int width = 64;
    for (std::int64_t row = 0; row < rows; ++row) {
        const float* source = scores + row * width;
        float best[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        std::int64_t ids[5] = {-1, -1, -1, -1, -1};
        for (int column = 0; column < width; ++column) {
            const float current = source[column];
            if (!std::isfinite(current)) {
                return 1;
            }
            if (current <= best[4]) {
                continue;
            }
            int position = 4;
            while (position > 0 && current > best[position - 1]) {
                best[position] = best[position - 1];
                ids[position] = ids[position - 1];
                --position;
            }
            best[position] = current;
            ids[position] = column;
        }
        for (int position = 0; position < 4; ++position) {
            if (best[position] == best[position + 1]) {
                return 2;
            }
            indices[row * 4 + position] = ids[position];
        }
    }
    return 0;
}
