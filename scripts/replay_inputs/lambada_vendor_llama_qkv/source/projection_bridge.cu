#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int input_cols = 4096;
constexpr int output_cols = 6144;
constexpr std::size_t workspace_bytes = 32U << 20;
constexpr std::uint64_t algorithm_fingerprint = UINT64_C(0xed5b2ec2cd3aa63e);
constexpr std::array<int, 4> physical_rows{256, 160, 160, 256};
using Algo = cublasLtMatmulAlgo_t;

thread_local char problem[512];

void require(bool valid, const char* reason) {
    if (!valid) throw std::runtime_error(reason);
}
void cuda_ok(cudaError_t status, const char* name) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(status));
}
void blas_ok(cublasStatus_t status, const char* name) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(name) + ": " + std::to_string(status));
}
template<class F>
int call(F fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(problem, sizeof(problem), "%s", e.what());
        return 1;
    } catch (...) {
        std::snprintf(problem, sizeof(problem), "Unexpected C++ bridge failure");
        return 1;
    }
}

std::uint64_t fingerprint(const Algo& a) {
    static_assert(sizeof(Algo) == 64, "Unrecognized cuBLASLt algorithm object");
    std::uint64_t out = UINT64_C(14695981039346656037);
    const auto* bytes = reinterpret_cast<const unsigned char*>(&a);
    for (std::size_t i = 0; i < sizeof(a); ++i)
        out = (out ^ bytes[i]) * UINT64_C(1099511628211);
    return out;
}

template<class T>
void config(const Algo& a, cublasLtMatmulAlgoConfigAttributes_t field, T expected) {
    T value{};
    std::size_t got = 0;
    blas_ok(cublasLtMatmulAlgoConfigGetAttribute(&a, field, &value, sizeof(value), &got),
            "query E218 public configuration");
    require(got == sizeof(value) && value == expected, "E218 public configuration changed");
}
void check_attributes(const Algo& a) {
    config<std::int32_t>(a, CUBLASLT_ALGO_CONFIG_ID, 21);
    config<std::uint32_t>(a, CUBLASLT_ALGO_CONFIG_TILE_ID, 20);
    config<std::uint32_t>(a, CUBLASLT_ALGO_CONFIG_STAGES_ID, 10);
    config<std::uint32_t>(a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1);
    config<std::uint32_t>(a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, 0);
    config<std::uint32_t>(a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 0);
    config<std::uint32_t>(a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 0);
    config<std::uint16_t>(a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, 0);
    config<std::uint16_t>(a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, 0);
    std::uint64_t flags = 0;
    std::size_t got = 0;
    blas_ok(cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                            &flags, sizeof(flags), &got), "query E218 implementation flags");
    require(got == sizeof(flags) && flags == 0x20202, "E218 numerical implementation flags changed");
}

struct Layout {
    cublasLtMatrixLayout_t handle = nullptr;
    void initialize(int rows, int cols) {
        blas_ok(cublasLtMatrixLayoutCreate(&handle, CUDA_R_16BF, rows, cols, cols), "create BF16 layout");
        const std::int32_t order = CUBLASLT_ORDER_ROW;
        blas_ok(cublasLtMatrixLayoutSetAttribute(handle, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
                "set row-major layout");
    }
    ~Layout() { if (handle) cublasLtMatrixLayoutDestroy(handle); }
};
struct Geometry {
    Layout a, c, d;
    void initialize(int rows) {
        a.initialize(rows, input_cols);
        c.initialize(rows, output_cols);
        d.initialize(rows, output_cols);
    }
};

struct Span {
    const void* ptr;
    std::size_t size;
};
void check_spans(const std::array<Span, 5>& spans, int device) {
    for (std::size_t i = 0; i < spans.size(); ++i) {
        auto start = reinterpret_cast<std::uintptr_t>(spans[i].ptr);
        require(start && start % 256 == 0 && spans[i].size > 0 &&
                start <= std::numeric_limits<std::uintptr_t>::max() - spans[i].size, "invalid device span");
        cudaPointerAttributes desc{};
        cuda_ok(cudaPointerGetAttributes(&desc, spans[i].ptr), "inspect device pointer");
        require(desc.type == cudaMemoryTypeDevice && desc.device == device &&
                desc.devicePointer == spans[i].ptr, "Torch pointer differs from device address or device");
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(spans[j].ptr);
            require(start + spans[i].size <= other || other + spans[j].size <= start, "device spans overlap");
        }
    }
}

struct Binding {
    const void* a = nullptr;
    const void* b = nullptr;
    const void* c = nullptr;
    void* d = nullptr;
    void* workspace = nullptr;
};
struct Projector {
    Layout weights;
    Geometry compact, wide;
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    Algo algorithm{};
    cudaStream_t stream = nullptr;
    int device = -1;
    std::array<Binding, physical_rows.size()> bindings{};

    ~Projector() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }

    const Geometry& geometry(int rows) const { return rows == 160 ? compact : wide; }

    bool find(const Geometry& shape, int limit, int& count) {
        std::array<cublasLtMatmulHeuristicResult_t, 24> results{};
        const auto status = cublasLtMatmulAlgoGetHeuristic(handle, op, shape.a.handle, weights.handle,
                shape.c.handle, shape.d.handle, preference, limit, results.data(), &count);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
            count = 0;
            return false;
        }
        blas_ok(status, "get pinned-geometry heuristics");
        require(count >= 0 && count <= limit, "invalid heuristic return count");
        bool found = false;
        for (int rank = 0; rank < count; ++rank) {
            const auto& item = results[rank];
            if (item.state != CUBLAS_STATUS_SUCCESS || fingerprint(item.algo) != algorithm_fingerprint)
                continue;
            require(item.workspaceSize == 0, "E218 descriptor heuristic scratch requirement changed");
            check_attributes(item.algo);
            if (fingerprint(algorithm) != algorithm_fingerprint)
                std::memcpy(&algorithm, &item.algo, sizeof(algorithm));
            else
                require(std::memcmp(&algorithm, &item.algo, sizeof(algorithm)) == 0,
                        "opaque descriptor fingerprint collision");
            found = true;
        }
        return found;
    }

    void initialize(cudaStream_t s, int* counts, unsigned long long* stream_id) {
        stream = s;
        require(reinterpret_cast<std::uintptr_t>(stream) > 2, "expected an explicit Torch CUDA stream");
        cuda_ok(cudaGetDevice(&device), "current CUDA device");
        int stream_device = -1;
        cuda_ok(cudaStreamGetDevice(stream, &stream_device), "get CUDA stream device");
        require(device == 0 && device == stream_device, "stream device differs from active CUDA device");
        unsigned int flags = 0;
        cuda_ok(cudaStreamGetFlags(stream, &flags), "get CUDA stream flags");
        require(flags == cudaStreamNonBlocking, "expected nonblocking Torch CUDA stream");
        cuda_ok(cudaStreamGetId(stream, stream_id), "read CUDA stream ID");

        weights.initialize(output_cols, input_cols);
        compact.initialize(160);
        wide.initialize(256);
        blas_ok(cublasLtCreate(&handle), "create cuBLASLt handle");
        blas_ok(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "FP32 accumulation and scaling");
        const std::int32_t trans = CUBLAS_OP_T;
        blas_ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans, sizeof(trans)),
                "transpose row-major weight");
        blas_ok(cublasLtMatmulPreferenceCreate(&preference), "create heuristic preference");
        const std::uint64_t scratch = workspace_bytes;
        const std::uint32_t align = 256;
        blas_ok(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &scratch, sizeof(scratch)), "set workspace preference");
        for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                          CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
            blas_ok(cublasLtMatmulPreferenceSetAttribute(preference, attr, &align, sizeof(align)),
                    "set pointer alignment preference");
        const bool c24 = find(compact, 24, counts[0]);
        const bool w24 = find(wide, 24, counts[1]);
        const bool c1 = find(compact, 1, counts[2]);
        const bool w1 = find(wide, 1, counts[3]);
        counts[4] = c24 | (w24 << 1) | (c1 << 2) | (w1 << 3);
        require(counts[4] && fingerprint(algorithm) == algorithm_fingerprint, "live exact E218 descriptor absent");
        for (const Geometry* shape : {&compact, &wide}) {
            cublasLtMatmulHeuristicResult_t out{};
            blas_ok(cublasLtMatmulAlgoCheck(handle, op, shape->a.handle, weights.handle, shape->c.handle,
                                            shape->d.handle, &algorithm, &out), "AlgoCheck fixed descriptor");
            require(out.state == CUBLAS_STATUS_SUCCESS && out.workspaceSize == 0,
                    "E218 AlgoCheck state or required scratch changed");
        }
        require(fingerprint(algorithm) == algorithm_fingerprint, "AlgoCheck modified the opaque descriptor");
    }

    void bind(int lane, const Binding& b) {
        require(lane >= 0 && lane < static_cast<int>(bindings.size()), "invalid route index");
        require(!bindings[lane].a, "route is already bound");
        const auto m = static_cast<std::size_t>(physical_rows[lane]);
        check_spans({{
            {b.a, m * input_cols * 2},
            {b.b, output_cols * input_cols * 2},
            {b.c, m * output_cols * 2},
            {b.d, m * output_cols * 2},
            {b.workspace, workspace_bytes},
        }}, device);
        bindings[lane] = b;
    }

    void dispatch(int lane) const {
        require(lane >= 0 && lane < static_cast<int>(bindings.size()) && bindings[lane].a, "unbound route index");
        const auto& b = bindings[lane];
        const auto& shape = geometry(physical_rows[lane]);
        const float alpha = 1, beta = 0;
        blas_ok(cublasLtMatmul(handle, op, &alpha, b.a, shape.a.handle, b.b, weights.handle, &beta, b.c,
                               shape.c.handle, b.d, shape.d.handle, &algorithm, b.workspace,
                               workspace_bytes, stream), "launch fixed descriptor");
    }
};
}

extern "C" {
const char* e230_error() { return problem; }

int e230_runtime(int* values, const char** runtime_path, const char** blas_path) {
    return call([&] {
        Dl_info loaded_runtime{}, loaded_blas{};
        require(dladdr(reinterpret_cast<const void*>(&cudaRuntimeGetVersion), &loaded_runtime) != 0 &&
                dladdr(reinterpret_cast<const void*>(&cublasLtMatmul), &loaded_blas) != 0,
                "cannot resolve actual CUDA/cuBLASLt library origins");
        *runtime_path = loaded_runtime.dli_fname;
        *blas_path = loaded_blas.dli_fname;
        cuda_ok(cudaRuntimeGetVersion(&values[0]), "get CUDA runtime version");
        cuda_ok(cudaDriverGetVersion(&values[1]), "get CUDA driver version");
        values[2] = static_cast<int>(cublasLtGetVersion());
        values[3] = static_cast<int>(cublasLtGetCudartVersion());
        require(values[0] == 12080 && values[1] == 13020 && values[2] == 120804 && values[3] == 12080,
                "loaded CUDA driver, runtime or cuBLASLt does not match E218");
    });
}

int e230_create(void* stream, void** handle, int* counts, unsigned long long* stream_id) {
    return call([&] {
        auto projector = std::make_unique<Projector>();
        projector->initialize(reinterpret_cast<cudaStream_t>(stream), counts, stream_id);
        *handle = projector.release();
    });
}
int e230_bind(void* handle, int lane, void* a, void* b, void* c, void* d, void* ws) {
    return call([&] { static_cast<Projector*>(handle)->bind(lane, {a, b, c, d, ws}); });
}
int e230_launch(void* handle, int lane) {
    return call([&] { static_cast<Projector*>(handle)->dispatch(lane); });
}
int e230_unbind(void* handle) {
    return call([&] {
        auto& project = *static_cast<Projector*>(handle);
        cuda_ok(cudaStreamSynchronize(project.stream), "synchronize before rebinding");
        project.bindings = {};
    });
}
int e230_confirm(void* handle) {
    return call([&] {
        require(fingerprint(static_cast<Projector*>(handle)->algorithm) == algorithm_fingerprint,
                "descriptor bytes changed after CUDA launches");
    });
}
void e230_close(void* handle) { delete static_cast<Projector*>(handle); }
}
