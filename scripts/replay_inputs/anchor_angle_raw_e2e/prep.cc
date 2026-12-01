#include <cmath>
#include <cstddef>

namespace {
void reduce(const double* x, const double* a, std::size_t width, const double* radii, double* stats) {
    double dot = 0.0;
    double norm_x_squared = 0.0;
    double norm_a_squared = 0.0;
    for (std::size_t d = 0; d < width; ++d) {
        const double xd = x[d];
        const double ad = a[d];
        dot += xd * ad;
        norm_x_squared += xd * xd;
        norm_a_squared += ad * ad;
    }
    stats[0] = dot;
    stats[1] = std::sqrt(norm_x_squared);
    stats[2] = std::sqrt(norm_a_squared);
    stats[3] = radii[0];
    stats[4] = radii[1];
}

template <bool per_row>
void prepare(const double* query, const double* query_anchor, const double* key_difference,
             const double* key_anchor, const double* radii, std::size_t pairs, std::size_t width,
             double* output) {
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto vector_offset = i * width;
        const auto radius_offset = per_row ? i * 4 : 0;
        const auto output_offset = i * 10;
        reduce(query + vector_offset, query_anchor + vector_offset, width,
               radii + radius_offset, output + output_offset);
        reduce(key_difference + vector_offset, key_anchor + vector_offset, width,
               radii + radius_offset + 2, output + output_offset + 5);
    }
}
}

extern "C" void angle_prepare_joint(const double* query, const double* query_anchor,
                                    const double* key_difference, const double* key_anchor,
                                    const double* radii, std::size_t pairs, std::size_t width,
                                    int per_row, double* output) {
    if (per_row) {
        prepare<true>(query, query_anchor, key_difference, key_anchor, radii, pairs, width, output);
    } else {
        prepare<false>(query, query_anchor, key_difference, key_anchor, radii, pairs, width, output);
    }
}
