#include "fixture.hpp"

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <utility>

namespace {

using namespace e218;
using Clock = std::chrono::steady_clock;
using Algo = cublasLtMatmulAlgo_t;
using Result = cublasLtMatmulHeuristicResult_t;
using AlgoSet = std::array<const Algo*,3>;

void cuda_ok(cudaError_t code, const char* op) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(code));
    }
}

void blas_ok(cublasStatus_t code, const char* op) {
    if (code != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(op) + ": cuBLAS status " + std::to_string(code));
    }
}

std::string hex(std::uint64_t value) {
    std::ostringstream s;
    s << std::hex << std::setw(16) << std::setfill('0') << value;
    return s.str();
}

std::string escaped(const std::string& input) {
    std::ostringstream s;
    s << '"';
    for (unsigned char ch : input) {
        if (ch == '"' || ch == '\\') {
            s << '\\' << ch;
        } else if (ch < 32) {
            s << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch);
        } else {
            s << ch;
        }
    }
    s << '"';
    return s.str();
}

const char* boolean(bool x) { return x ? "true" : "false"; }

void deadline(Clock::time_point start) {
    require(Clock::now()-start < std::chrono::seconds(300), "bounded experiment wall time expired");
}

std::string fingerprint(const Algo& algo) {
    auto h = UINT64_C(14695981039346656037);
    const auto* ptr = reinterpret_cast<const unsigned char*>(&algo);
    for (std::size_t i = 0; i < sizeof(algo); ++i) h = fnv(h, ptr[i]);
    return hex(h);
}

struct Buffer {
    void* pointer = nullptr;
    explicit Buffer(std::size_t bytes) {
        cuda_ok(cudaMalloc(&pointer,bytes),"cudaMalloc");
        require(reinterpret_cast<std::uintptr_t>(pointer) % 256 == 0, "allocation alignment below 256 bytes");
    }
    ~Buffer() { if (pointer) cudaFree(pointer); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Layout {
    cublasLtMatrixLayout_t value = nullptr;
    Layout(int r, int c) {
        blas_ok(cublasLtMatrixLayoutCreate(&value, CUDA_R_16BF, r, c, c),"BF16 row-major layout creation");
        std::int32_t order = CUBLASLT_ORDER_ROW;
        blas_ok(cublasLtMatrixLayoutSetAttribute(value,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)),
                "row-major layout order");
    }
    ~Layout() { if (value) cublasLtMatrixLayoutDestroy(value); }
    Layout(const Layout&) = delete;
    Layout& operator=(const Layout&) = delete;
};

struct Dimensions {
    Layout a;
    Layout c;
    Layout d;
    Dimensions(int m,int n) : a(m,k), c(m,n), d(m,n) {}
};

struct Vendor {
    const int n;
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cudaStream_t stream = nullptr;
    Layout b;
    Dimensions compact;
    Dimensions wide;
    Buffer a_ptr;
    Buffer b_ptr;
    Buffer c_ptr;
    Buffer d_ptr;
    Buffer workspace;
    std::vector<Word> physical;
    float alpha = 1, beta = 0;

    explicit Vendor(int width)
        : n(width), b(width,k), compact(compact_m,width), wide(wide_m,width),
          a_ptr(index(wide_m,k)*sizeof(Word)), b_ptr(index(width,k)*sizeof(Word)),
          c_ptr(index(wide_m,width)*sizeof(Word)), d_ptr(index(wide_m,width)*sizeof(Word)),
          workspace(workspace_bytes) {
        blas_ok(cublasLtCreate(&handle),"cublasLtCreate");
        blas_ok(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F),"FP32 accumulate/scale");
        std::int32_t trans = CUBLAS_OP_T;
        blas_ok(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&trans,sizeof(trans)),
                "transpose row-major weights");
        blas_ok(cublasLtMatmulPreferenceCreate(&pref),"cublasLtMatmulPreferenceCreate");
        const std::uint64_t ws = workspace_bytes;
        const std::uint32_t alignment = 256;
        blas_ok(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)),
                "set workspace preference");
        for (auto setting : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
            blas_ok(cublasLtMatmulPreferenceSetAttribute(pref,setting,&alignment,sizeof(alignment)),
                    "set exact base-pointer alignment preference");
        }
        cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"one nonblocking CUDA stream");
        cuda_ok(cudaMemsetAsync(c_ptr.pointer,0,index(wide_m,n)*sizeof(Word),stream),"zero C");
        cuda_ok(cudaMemsetAsync(workspace.pointer,0,workspace_bytes,stream),"initialize workspace");
        cuda_ok(cudaStreamSynchronize(stream),"initial synchronization");
    }

    Vendor(const Vendor&) = delete;
    Vendor& operator=(const Vendor&) = delete;

    ~Vendor() {
        if (stream) cudaStreamDestroy(stream);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }

    const Dimensions& shape(Lane lane) const { return lane == Lane::compact ? compact : wide; }

    std::vector<Result> heuristic(Lane lane, int requested) {
        auto& q = shape(lane);
        std::vector<Result> items(static_cast<std::size_t>(requested));
        int returned = 0;
        const auto s = cublasLtMatmulAlgoGetHeuristic(handle,op,q.a.value,b.value,q.c.value,q.d.value,pref,
                                                     requested,items.data(),&returned);
        if (s == CUBLAS_STATUS_NOT_SUPPORTED) {
            returned = 0;
        } else {
            blas_ok(s,"cublasLtMatmulAlgoGetHeuristic");
        }
        require(returned >= 0 && returned <= requested, "heuristic returned count outside request");
        items.resize(static_cast<std::size_t>(returned));
        std::cout << "{\"event\":\"heuristics\",\"m\":" << rows(lane) << ",\"requested\":" << requested
                  << ",\"api_status\":" << static_cast<int>(s) << ",\"returned\":" << items.size() << ",\"ranks\":[";
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i) std::cout << ',';
            const auto& x = items[i];
            std::cout << "{\"rank\":" << i << ",\"state\":" << static_cast<int>(x.state)
                      << ",\"workspace_bytes\":" << x.workspaceSize;
            if (x.state == CUBLAS_STATUS_SUCCESS) {
                std::cout << ",\"descriptor_fingerprint_fnv64\":" << escaped(fingerprint(x.algo));
            }
            std::cout << '}';
        }
        std::cout << "]}" << std::endl;
        return items;
    }

    struct Check {
        cublasStatus_t status;
        std::optional<Result> result;
        bool viable() const {
            return status == CUBLAS_STATUS_SUCCESS && result &&
                   result->state == CUBLAS_STATUS_SUCCESS && result->workspaceSize <= workspace_bytes;
        }
    };

    Check check(Lane lane, const Algo& algo) {
        auto& q = shape(lane);
        Result value{};
        const auto out = cublasLtMatmulAlgoCheck(handle,op,q.a.value,b.value,q.c.value,q.d.value,&algo,&value);
        return {out,out == CUBLAS_STATUS_SUCCESS ? std::optional<Result>(value) : std::nullopt};
    }

    void upload_weight(const Fixture& f) {
        cuda_ok(cudaMemcpyAsync(b_ptr.pointer,f.weight.data(),f.weight.size()*sizeof(Word),cudaMemcpyHostToDevice,
                                stream),"upload fixed B");
    }

    void upload_input(const Fixture& f,Lane lane) {
        const auto& x = f.input[static_cast<unsigned>(lane)];
        cuda_ok(cudaMemcpyAsync(a_ptr.pointer,x.data(),x.size()*sizeof(Word),cudaMemcpyHostToDevice,stream),
                "upload exact physical A");
    }

    cublasStatus_t call(Lane lane,const Algo& algo) {
        auto& q = shape(lane);
        return cublasLtMatmul(handle,op,&alpha,a_ptr.pointer,q.a.value,b_ptr.pointer,b.value,&beta,c_ptr.pointer,
                             q.c.value,d_ptr.pointer,q.d.value,&algo,workspace.pointer,workspace_bytes,stream);
    }

    bool retrieve(Lane lane,const Algo& algo,cublasStatus_t& status) {
        const std::size_t volume = index(rows(lane),n);
        cuda_ok(cudaMemsetAsync(d_ptr.pointer,0xff,volume*sizeof(Word),stream),"poison D before fidelity launch");
        status = call(lane,algo);
        if (status == CUBLAS_STATUS_SUCCESS) {
            physical.resize(volume);
            cuda_ok(cudaMemcpyAsync(physical.data(),d_ptr.pointer,volume*sizeof(Word),cudaMemcpyDeviceToHost,
                                    stream),"download fidelity output");
        }
        cuda_ok(cudaStreamSynchronize(stream),"fidelity CUDA completion");
        return status == CUBLAS_STATUS_SUCCESS;
    }
};

void check_json(const Vendor::Check& c) {
    std::cout << "{\"status\":" << static_cast<int>(c.status) << ",\"viable\":" << boolean(c.viable());
    if (c.result) {
        std::cout << ",\"state\":" << static_cast<int>(c.result->state)
                  << ",\"workspace_bytes\":" << c.result->workspaceSize << ",\"waves\":";
        if (std::isfinite(c.result->wavesCount)) std::cout << c.result->wavesCount;
        else std::cout << "null";
    }
    std::cout << '}';
}

template <typename T>
void algo_attr(const Algo& algo,cublasLtMatmulAlgoConfigAttributes_t name,const char* label,bool first=false) {
    T out{};
    std::size_t received = 0;
    const auto status = cublasLtMatmulAlgoConfigGetAttribute(&algo,name,&out,sizeof(out),&received);
    if (!first) std::cout << ',';
    std::cout << escaped(label) << ":{\"status\":" << static_cast<int>(status)
              << ",\"bytes\":" << received << ",\"value\":";
    if (status == CUBLAS_STATUS_SUCCESS && received == sizeof(out)) std::cout << +out;
    else std::cout << "null";
    std::cout << '}';
}

void attributes(const Algo& algo) {
    std::cout << '{';
    algo_attr<std::int32_t>(algo,CUBLASLT_ALGO_CONFIG_ID,"id",true);
    algo_attr<std::uint32_t>(algo,CUBLASLT_ALGO_CONFIG_TILE_ID,"tile");
    algo_attr<std::uint32_t>(algo,CUBLASLT_ALGO_CONFIG_STAGES_ID,"stages");
    algo_attr<std::uint32_t>(algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,"split_k");
    algo_attr<std::uint32_t>(algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,"reduction_scheme");
    algo_attr<std::uint32_t>(algo,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,"swizzle");
    algo_attr<std::uint32_t>(algo,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,"custom_option");
    algo_attr<std::uint16_t>(algo,CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,"inner_shape");
    algo_attr<std::uint16_t>(algo,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,"cluster_shape");
    std::uint64_t flags = 0;
    std::size_t received = 0;
    const auto status = cublasLtMatmulAlgoCapGetAttribute(&algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                                          &flags,sizeof(flags),&received);
    std::cout << ",\"numerical_impl_flags\":{\"status\":" << static_cast<int>(status)
              << ",\"bytes\":" << received << ",\"hex\":";
    if (status == CUBLAS_STATUS_SUCCESS && received == sizeof(flags)) std::cout << escaped(hex(flags));
    else std::cout << "null";
    std::cout << "}}";
}

struct Candidate {
    Algo config;
    std::vector<std::string> sources;
};

bool eligible(const Result& r) {
    return r.state == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= workspace_bytes;
}

void insert(std::vector<Candidate>& union_list,const Result& r,const std::string& origin) {
    if (!eligible(r)) return;
    auto location = std::find_if(union_list.begin(),union_list.end(),[&](const Candidate& x) {
        return std::memcmp(&x.config,&r.algo,sizeof(Algo)) == 0;
    });
    if (location == union_list.end()) {
        union_list.push_back({r.algo,{origin}});
    } else {
        location->sources.push_back(origin);
    }
}

struct Fidelity {
    std::size_t attempted = 0;
    std::size_t compact_prefix = 0;
    std::size_t prefix_shifted = 0;
    std::size_t compact_shifted = 0;
    std::array<std::size_t,3> within{};
    std::array<Integrity,3> integral{};
    std::vector<std::array<std::uint64_t,3>> first_crops;
    bool launchable = true;
    std::optional<Lane> refused_lane;
    std::optional<std::uint64_t> refused_seed;
    std::optional<int> launch_status;
    bool integrity_ok() const {
        return std::all_of(integral.begin(),integral.end(),[](const Integrity& v) {
            return v.dead == 0 && v.exact_fail == 0 && v.reference_fail == 0 && v.nonfinite == 0;
        });
    }
    bool exact() const {
        return launchable && attempted == seeds.size()*lanes.size()*repeats && integrity_ok() &&
               compact_prefix == 0 && prefix_shifted == 0 && compact_shifted == 0 &&
               std::all_of(within.begin(),within.end(),[](std::size_t x) { return x == 0; });
    }
};

void add(Integrity& a,const Integrity& b) {
    a.exact_fail += b.exact_fail;
    a.reference_fail += b.reference_fail;
    a.nonfinite += b.nonfinite;
    a.dead += b.dead;
}

Fidelity fidelity(Vendor& gpu,const AlgoSet& a,const std::vector<Fixture>& fixtures,Clock::time_point start) {
    Fidelity q;
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
        const auto& f = fixtures[i];
        gpu.upload_weight(f);
        std::array<std::vector<Word>,3> first;
        for (int rep = 0; rep < repeats; ++rep) {
            std::array<std::vector<Word>,3> crops;
            for (unsigned shift = 0; shift < lanes.size(); ++shift) {
                deadline(start);
                const auto j = (i+static_cast<unsigned>(rep)+shift) % lanes.size();
                const auto lane = lanes[j];
                gpu.upload_input(f,lane);
                cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
                ++q.attempted;
                if (!gpu.retrieve(lane,*a[j],status)) {
                    q.launchable = false;
                    q.refused_lane = lane;
                    q.refused_seed = f.seed;
                    q.launch_status = static_cast<int>(status);
                    return q;
                }
                crops[j] = gather(gpu.physical,lane,f.n);
                add(q.integral[j],integrity(f,lane,gpu.physical,crops[j]));
            }
            q.compact_prefix += different(crops[0],crops[1]);
            q.prefix_shifted += different(crops[1],crops[2]);
            q.compact_shifted += different(crops[0],crops[2]);
            if (rep == 0) first = std::move(crops);
            else for (std::size_t j=0; j<lanes.size(); ++j) q.within[j] += different(first[j],crops[j]);
        }
        q.first_crops.push_back({digest_words(first[0]),digest_words(first[1]),digest_words(first[2])});
    }
    return q;
}

void fidelity_json(const Fidelity& x) {
    std::cout << "{\"attempted_launches\":" << x.attempted << ",\"launchable\":" << boolean(x.launchable)
              << ",\"strict_exact\":" << boolean(x.exact())
              << ",\"compact_prefix_bit_mismatches\":" << x.compact_prefix
              << ",\"prefix_shifted_bit_mismatches\":" << x.prefix_shifted
              << ",\"compact_shifted_bit_mismatches\":" << x.compact_shifted << ",\"checks_by_layout\":[";
    for (std::size_t j=0; j<lanes.size(); ++j) {
        if (j) std::cout << ',';
        const auto& v = x.integral[j];
        std::cout << "{\"name\":" << escaped(lane_name(lanes[j])) << ",\"repeat_bit_mismatches\":" << x.within[j]
                  << ",\"exact_sentinel_misses\":" << v.exact_fail << ",\"fp64_sentinel_misses\":" << v.reference_fail
                  << ",\"nonfinite_active\":" << v.nonfinite << ",\"nonzero_dead\":" << v.dead << '}';
    }
    std::cout << "],\"crop_fnv64_by_seed\":[";
    for (std::size_t i=0; i<x.first_crops.size(); ++i) {
        if (i) std::cout << ',';
        const auto& a = x.first_crops[i];
        std::cout << '[' << escaped(hex(a[0])) << ',' << escaped(hex(a[1])) << ',' << escaped(hex(a[2])) << ']';
    }
    std::cout << ']';
    if (x.refused_lane) {
        std::cout << ",\"refused_lane\":" << escaped(lane_name(*x.refused_lane))
                  << ",\"refused_seed\":" << *x.refused_seed << ",\"launch_status\":" << *x.launch_status;
    }
    std::cout << '}';
}

struct Event {
    cudaEvent_t value = nullptr;
    Event() { cuda_ok(cudaEventCreate(&value),"timing event creation"); }
    ~Event() { if (value) cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

struct Route {
    std::string name;
    Lane lane;
    const Algo* config;
    std::vector<double> per_call_us;
};

void timed(Vendor& gpu,std::vector<Route>& routes,const Fixture& f,Clock::time_point start) {
    if (routes.empty()) return;
    gpu.upload_weight(f);
    Event begin,end;
    for (auto& r : routes) {
        deadline(start);
        gpu.upload_input(f,r.lane);
        for (int i=0; i<warm; ++i) blas_ok(gpu.call(r.lane,*r.config),"timing warmup");
        cuda_ok(cudaStreamSynchronize(gpu.stream),"warmup completion");
    }
    for (int block=0; block<timing_rounds; ++block) {
        for (std::size_t pass=0; pass<routes.size(); ++pass) {
            deadline(start);
            const auto offset = (block%2 == 0) ? pass : routes.size()-1-pass;
            const auto j = (static_cast<std::size_t>(block)+offset)%routes.size();
            auto& r = routes[j];
            gpu.upload_input(f,r.lane);
            blas_ok(gpu.call(r.lane,*r.config),"prepare matched timing route");
            cuda_ok(cudaEventRecord(begin.value,gpu.stream),"begin event");
            for (int i=0; i<timed_calls; ++i) blas_ok(gpu.call(r.lane,*r.config),"timed vendor matmul");
            cuda_ok(cudaEventRecord(end.value,gpu.stream),"end event");
            cuda_ok(cudaEventSynchronize(end.value),"timed event completion");
            float elapsed_ms = 0;
            cuda_ok(cudaEventElapsedTime(&elapsed_ms,begin.value,end.value),"elapsed CUDA event time");
            require(std::isfinite(elapsed_ms) && elapsed_ms>0,"invalid CUDA event measurement");
            r.per_call_us.push_back(static_cast<double>(elapsed_ms)*1000.0/timed_calls);
        }
    }
    for (const auto& r : routes) {
        std::cout << "{\"event\":\"timing\",\"route\":" << escaped(r.name)
                  << ",\"m\":" << rows(r.lane) << ",\"fixed_launches_per_sample\":" << timed_calls
                  << ",\"descriptor_fingerprint_fnv64\":" << escaped(fingerprint(*r.config))
                  << ",\"microseconds_by_block\":[";
        for (std::size_t i=0; i<r.per_call_us.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << r.per_call_us[i];
        }
        std::cout << "]}" << std::endl;
    }
}

int run(int n) {
    const auto start = Clock::now();
    int count = 0, runtime = 0, driver = 0;
    cuda_ok(cudaGetDeviceCount(&count),"visible CUDA devices");
    require(count == 1, "standalone trial requires one visible GPU");
    cuda_ok(cudaSetDevice(0),"set sole visible device");
    cudaDeviceProp prop{};
    cuda_ok(cudaGetDeviceProperties(&prop,0),"device property");
    cuda_ok(cudaRuntimeGetVersion(&runtime),"CUDA runtime version");
    cuda_ok(cudaDriverGetVersion(&driver),"CUDA driver version");
    require(runtime == 12080 && std::string(prop.name).find("RTX PRO 6000") != std::string::npos,
            "wrong runtime or target GPU device");
    std::cout << "{\"event\":\"header\",\"study\":\"E218\",\"n\":" << n << ",\"k\":" << k
              << ",\"m\":[160,256],\"seeds\":[" << seeds[0] << ',' << seeds[1] << ',' << seeds[2] << ']'
              << ",\"device\":" << escaped(prop.name) << ",\"compute_capability\":[" << prop.major << ',' << prop.minor << ']'
              << ",\"cuda_runtime\":" << runtime << ",\"cuda_driver\":" << driver
              << ",\"cublaslt_version\":" << cublasLtGetVersion() << ",\"cublaslt_cudart\":" << cublasLtGetCudartVersion()
              << ",\"opaque_config_bytes\":" << sizeof(Algo) << ",\"workspace_bytes\":" << workspace_bytes
              << ",\"heuristics_requested_per_m\":" << heuristic_count
              << ",\"repetitions_per_seed_layout\":" << repeats << ",\"only_generated_data\":true}" << std::endl;

    Vendor gpu(n);
    std::vector<Fixture> fixtures;
    for (auto seed : seeds) {
        fixtures.push_back(fixture(seed,n));
        const auto& f = fixtures.back();
        std::cout << "{\"event\":\"fixture\",\"seed\":" << seed << ",\"compact_input_fnv64\":"
                  << escaped(hex(digest_words(f.input[0]))) << ",\"wide_prefix_input_fnv64\":"
                  << escaped(hex(digest_words(f.input[1]))) << ",\"wide_shifted_input_fnv64\":"
                  << escaped(hex(digest_words(f.input[2]))) << ",\"weight_fnv64\":"
                  << escaped(hex(digest_words(f.weight))) << "}" << std::endl;
    }

    const auto top_c = gpu.heuristic(Lane::compact,heuristic_count);
    const auto top_w = gpu.heuristic(Lane::prefix,heuristic_count);
    const auto def_c = gpu.heuristic(Lane::compact,1);
    const auto def_w = gpu.heuristic(Lane::prefix,1);

    std::vector<Candidate> candidates;
    candidates.reserve(2*heuristic_count+2);
    for (int rank=0; rank<heuristic_count; ++rank) {
        const auto i = static_cast<std::size_t>(rank);
        if (i < top_c.size()) insert(candidates,top_c[i],"compact_rank_"+std::to_string(rank));
        if (i < top_w.size()) insert(candidates,top_w[i],"wide_rank_"+std::to_string(rank));
    }
    if (!def_c.empty()) insert(candidates,def_c[0],"compact_rank_one_default");
    if (!def_w.empty()) insert(candidates,def_w[0],"wide_rank_one_default");

    std::size_t both = 0, launched = 0, exact_count = 0;
    std::optional<std::size_t> chosen;
    for (std::size_t i=0; i<candidates.size(); ++i) {
        deadline(start);
        const auto& x = candidates[i];
        const auto c = gpu.check(Lane::compact,x.config);
        const auto w = gpu.check(Lane::prefix,x.config);
        std::cout << "{\"event\":\"candidate_check\",\"ordinal\":" << i
                  << ",\"descriptor_fingerprint_fnv64\":" << escaped(fingerprint(x.config))
                  << ",\"origin\":[";
        for (std::size_t j=0; j<x.sources.size(); ++j) {
            if (j) std::cout << ',';
            std::cout << escaped(x.sources[j]);
        }
        std::cout << "],\"config\":";
        attributes(x.config);
        std::cout << ",\"compact_check\":";
        check_json(c);
        std::cout << ",\"wide_check\":";
        check_json(w);
        std::cout << '}' << std::endl;
        if (!c.viable() || !w.viable()) continue;
        ++both;
        const auto r = fidelity(gpu,{&x.config,&x.config,&x.config},fixtures,start);
        launched += r.launchable;
        if (r.exact()) {
            ++exact_count;
            if (!chosen) chosen = i;
        }
        std::cout << "{\"event\":\"candidate_fidelity\",\"ordinal\":" << i
                  << ",\"result\":";
        fidelity_json(r);
        std::cout << '}' << std::endl;
    }

    const bool def_c_have = !def_c.empty() && eligible(def_c[0]);
    const bool def_w_have = !def_w.empty() && eligible(def_w[0]);
    const auto dc = def_c_have ? std::optional<Vendor::Check>(gpu.check(Lane::compact,def_c[0].algo)) : std::nullopt;
    const auto dw = def_w_have ? std::optional<Vendor::Check>(gpu.check(Lane::prefix,def_w[0].algo)) : std::nullopt;
    std::cout << "{\"event\":\"default_check\",\"compact\":";
    if (dc) check_json(*dc); else std::cout << "null";
    std::cout << ",\"wide\":";
    if (dw) check_json(*dw); else std::cout << "null";
    std::cout << '}' << std::endl;
    bool defaults_timeable = false;
    if (dc && dw && dc->viable() && dw->viable()) {
        const auto r = fidelity(gpu,{&def_c[0].algo,&def_w[0].algo,&def_w[0].algo},fixtures,start);
        defaults_timeable = r.launchable && r.integrity_ok();
        std::cout << "{\"event\":\"default_fidelity\",\"timing_eligible\":" << boolean(defaults_timeable)
                  << ",\"result\":";
        fidelity_json(r);
        std::cout << '}' << std::endl;
    }

    std::vector<Route> timing;
    if (defaults_timeable) {
        for (auto lane : lanes) {
            timing.push_back({std::string("default_")+lane_name(lane),lane,
                              lane == Lane::compact ? &def_c[0].algo : &def_w[0].algo,{}});
        }
    }
    if (chosen) {
        for (auto lane : lanes) {
            timing.push_back({std::string("shared_")+lane_name(lane),lane,&candidates[*chosen].config,{}});
        }
    }
    timed(gpu,timing,fixtures.back(),start);
    const char* conclusion = exact_count ? "shared_exact"
                           : launched ? "no_shared_bit_exact"
                           : both ? "no_shared_pointer_launchable"
                           : "no_shared_algocheck_viable";
    std::cout << "{\"event\":\"terminal\",\"status\":" << escaped(conclusion)
              << ",\"candidate_union\":" << candidates.size() << ",\"both_shape_checks\":" << both
              << ",\"launchable_on_all_three\":" << launched << ",\"strict_exact\":" << exact_count
              << ",\"default_pair_timed\":" << boolean(defaults_timeable) << ",\"selected_timed_ordinal\":";
    if (chosen) std::cout << *chosen; else std::cout << "null";
    std::cout << ",\"timed_routes\":" << timing.size()
              << ",\"elapsed_s\":" << std::chrono::duration<double>(Clock::now()-start).count() << "}" << std::endl;
    return 0;
}

}  // namespace

int main(int argc,char** argv) {
    std::cout << std::setprecision(12);
    try {
        e218::require(argc <= 2, "Usage: projection_search [1024|6144]");
        const std::string choice = argc == 2 ? argv[1] : "1024";
        e218::require(choice == "1024" || choice == "6144", "only the frozen N1024 or optional N6144 may run");
        return run(std::stoi(choice));
    } catch (const std::exception& error) {
        std::cout << "{\"event\":\"terminal\",\"status\":\"technical_stop\",\"error\":"
                  << escaped(error.what()) << "}" << std::endl;
        return 3;
    }
}
