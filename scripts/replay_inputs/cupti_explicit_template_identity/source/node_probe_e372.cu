#ifndef E372_CUPTI
#error "E372 requires its registered direct CUPTI build"
#endif

#include <cuda.h>
#include <cuda_runtime.h>
#ifdef E372_CUPTI
#include <cupti.h>
#endif

#include "probe_host.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

extern "C" __global__ void e323_same_symbol(
    const e323::word* input, const e323::word* context, e323::word* output, int count, int context_count, e323::word salt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = (input[i] ^ salt) + 3u * context[i % context_count];
}

namespace {
using namespace e323;
constexpr int width = 48;
constexpr int count = width * batch;
constexpr const char* scope_names[] = {"input", "label", "launch"};

void require(bool condition, const char* label) {
    if (!condition) throw std::runtime_error(label);
}

void checked(cudaError_t result, const char* api) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(api) + "\tCUDA\t" + std::to_string(result));
}

void checked(CUresult result, const char* api) {
    if (result != CUDA_SUCCESS)
        throw std::runtime_error(std::string(api) + "\tDRIVER\t" + std::to_string(result));
}

struct Buffer {
    word* pointer = nullptr;
    explicit Buffer(int words) { checked(cudaMalloc(&pointer, words * sizeof(word)), "cudaMalloc"); }
    ~Buffer() { if (pointer) cudaFree(pointer); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

#ifdef E372_CUPTI
void checked(CUptiResult result, const char* api) {
    if (result != CUPTI_SUCCESS)
        throw std::runtime_error(std::string(api) + "\tCUPTI\t" + std::to_string(result));
}

constexpr auto external_kind = CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0;
thread_local unsigned current_op = 0;
thread_local CUcontext probe_context = nullptr;
thread_local unsigned lifecycle_phase = 0;
std::atomic<unsigned> resource_counts[2][3] {};

void observe_lifecycle(CUpti_CallbackId cbid) {
    if (!lifecycle_phase) return;
    unsigned kind;
    switch (cbid) {
    case CUPTI_CBID_RESOURCE_GRAPH_CLONED: kind = 0; break;
    case CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED: kind = 1; break;
    case CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED: kind = 2; break;
    default: return;
    }
    ++resource_counts[lifecycle_phase - 1][kind];
}
std::atomic<int> callback_error{0};
std::atomic<unsigned> buffers_delivered{0};
std::atomic<std::size_t> dropped{0};
std::mutex records_mutex;
std::vector<std::string> records;

template<class... Parts> void append(Parts... parts) {
    std::ostringstream row;
    std::size_t column = 0;
    ((row << (column++ ? "\t" : "") << parts), ...);
    const std::lock_guard<std::mutex> lock(records_mutex);
    if (records.size() >= 4096) {
        callback_error.store(-4);
        return;
    }
    records.emplace_back(row.str());
}

bool traced_callback(std::string_view name, bool driver) {
    if (driver)
        return name == "cuMemcpyDtoDAsync" || name == "cuMemcpyDtoDAsync_v2" ||
               name == "cuMemcpyDtoDAsync_ptsz" || name == "cuMemcpyDtoDAsync_v2_ptsz" ||
               name == "cuMemcpyAsync" || name == "cuMemcpyAsync_ptsz";
    return name == "cudaMemcpyAsync" || name == "cudaMemcpyAsync_v3020" ||
           name == "cudaMemcpyAsync_ptsz" || name == "cudaMemcpyAsync_ptsz_v7000" ||
           name == "cudaGraphLaunch" || name == "cudaGraphLaunch_v10000" ||
           name == "cudaGraphLaunch_ptsz" || name == "cudaGraphLaunch_ptsz_v10000";
}

void CUPTIAPI api_callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void* data) {
    if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
        // The diagnostic intentionally counts typed event names without interpreting cbdata.
        observe_lifecycle(cbid);
        return;
    }
    if (!current_op || (domain != CUPTI_CB_DOMAIN_RUNTIME_API && domain != CUPTI_CB_DOMAIN_DRIVER_API)) return;
    const bool driver = domain == CUPTI_CB_DOMAIN_DRIVER_API;
    const auto& entry = *static_cast<const CUpti_CallbackData*>(data);
    const std::string_view name = entry.functionName ? entry.functionName : "";
    if (!traced_callback(name, driver)) return;
    try {
        const bool leaving = entry.callbackSite == CUPTI_API_EXIT;
        require(leaving || entry.callbackSite == CUPTI_API_ENTER, "unregistered scoped callback site");
        require(!leaving || entry.functionReturnValue, "missing scoped callback result");
        int status = 0;
        if (leaving)
            status = driver ? static_cast<int>(*static_cast<const CUresult*>(entry.functionReturnValue))
                            : static_cast<int>(*static_cast<const cudaError_t*>(entry.functionReturnValue));
        append("callback", driver ? "driver" : "runtime", current_op, cbid,
               entry.correlationId, leaving ? 1 : 0, entry.context == probe_context && probe_context ? 1 : 0,
               status, name);
    } catch (...) {
        callback_error.store(-1);
    }
}

void CUPTIAPI buffer_request(std::uint8_t** buffer, std::size_t* size, std::size_t* max_records) {
    *size = 1024 * 1024;
    *max_records = 0;
    *buffer = static_cast<std::uint8_t*>(std::aligned_alloc(8, *size));
    if (!*buffer) {
        *size = 0;
        callback_error.store(-2);
    }
}

void process_record(const CUpti_Activity* record) {
    switch (record->kind) {
    case CUPTI_ACTIVITY_KIND_DRIVER:
    case CUPTI_ACTIVITY_KIND_RUNTIME: {
        const auto& r = *reinterpret_cast<const CUpti_ActivityAPI*>(record);
        append(record->kind == CUPTI_ACTIVITY_KIND_RUNTIME ? "runtime" : "driver",
               r.cbid, r.correlationId, r.start, r.end, r.returnValue);
        break;
    }
    case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
        const auto& r = *reinterpret_cast<const CUpti_ActivityExternalCorrelation*>(record);
        if (r.externalKind == external_kind) append("external", r.externalId, r.correlationId);
        else callback_error.store(-5);
        break;
    }
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
#ifdef E372_SOURCE_FIELDS
        const auto& r = *reinterpret_cast<const CUpti_ActivityKernel13*>(record);
        append("kernel-origin", r.correlationId, r.graphId, r.graphNodeId, r.sourceGraphId, r.sourceGraphNodeId);
#else
        const auto& r = *reinterpret_cast<const CUpti_ActivityKernel9*>(record);
#endif
        append("kernel", r.correlationId, r.graphId, r.graphNodeId, r.start, r.end,
               r.gridX, r.gridY, r.gridZ, r.blockX, r.blockY, r.blockZ,
               r.contextId, r.streamId, r.name ? r.name : "");
        break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
#ifdef E372_SOURCE_FIELDS
        const auto& r = *reinterpret_cast<const CUpti_ActivityMemcpy7*>(record);
#else
        const auto& r = *reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
#endif
        append("copy", r.correlationId, r.runtimeCorrelationId, r.graphId, r.graphNodeId,
               r.start, r.end, r.bytes, r.copyCount, r.contextId, r.streamId,
               r.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOD ? "d2d" : "other");
        break;
    }
    default: callback_error.store(-6); break;
    }
}

void CUPTIAPI buffer_complete(CUcontext context, std::uint32_t stream, std::uint8_t* buffer,
                              std::size_t, std::size_t valid_size) {
    ++buffers_delivered;
    try {
        CUpti_Activity* record = nullptr;
        while (valid_size) {
            const auto result = cuptiActivityGetNextRecord(buffer, valid_size, &record);
            if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
            if (result != CUPTI_SUCCESS) {
                callback_error.store(static_cast<int>(result));
                break;
            }
            process_record(record);
        }
        std::size_t lost = 0;
        const auto result = cuptiActivityGetNumDroppedRecords(context, stream, &lost);
        if (result != CUPTI_SUCCESS) callback_error.store(static_cast<int>(result));
        dropped += lost;
    } catch (...) {
        callback_error.store(-3);
    }
    std::free(buffer);
}

constexpr CUpti_ActivityKind kinds[] = {
    CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_DRIVER, CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
};

template<class F> void operation(unsigned id, F run) {
    require(!current_op, "unexpected nested operation");
    checked(cuptiActivityPushExternalCorrelationId(external_kind, id), "cuptiActivityPushExternalCorrelationId");
    current_op = id;
    const auto result = run();
    current_op = 0;
    std::uint64_t last = 0;
    checked(cuptiActivityPopExternalCorrelationId(external_kind, &last), "cuptiActivityPopExternalCorrelationId");
    require(last == id, "CUPTI external correlation stack mismatch");
    checked(result, scope_names[(id - 1) % 3]);
}
#else
template<class F> void operation(unsigned id, F run) { checked(run(), scope_names[(id - 1) % 3]); }
#endif

cudaGraphNode_t add_body(cudaGraph_t graph, cudaGraphNode_t dependency, word* input, word* context,
                         word* output, int words, int context_count, word salt) {
    cudaGraphNode_t node{};
    cudaKernelNodeParams params{};
    void* args[] = {&input, &context, &output, &words, &context_count, &salt};
    params.func = reinterpret_cast<void*>(e323_same_symbol);
    params.gridDim = dim3((words + threads - 1) / threads, 1, 1);
    params.blockDim = dim3(threads, 1, 1);
    params.kernelParams = args;
    checked(cudaGraphAddKernelNode(&node, graph, dependency ? &dependency : nullptr,
                                   dependency ? 1 : 0, &params), "cudaGraphAddKernelNode");
    cudaKernelNodeParams observed{};
    checked(cudaGraphKernelNodeGetParams(node, &observed), "cudaGraphKernelNodeGetParams");
    require(observed.func != nullptr && observed.gridDim.x == params.gridDim.x &&
            observed.gridDim.y == 1 && observed.gridDim.z == 1 &&
            observed.blockDim.x == threads && observed.blockDim.y == 1 && observed.blockDim.z == 1,
            "constructed kernel shape or symbol mismatch");
    return node;
}

void stage_copy(unsigned id, word* dest, const word* src, std::size_t bytes, cudaStream_t stream) {
    operation(id, [&] {
        return cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(dest), reinterpret_cast<CUdeviceptr>(src),
                                bytes, reinterpret_cast<CUstream>(stream));
    });
}

void exact_graph(cudaGraph_t graph, cudaGraphNode_t a, cudaGraphNode_t b) {
    std::size_t nodes = 0, edges = 0;
    checked(cudaGraphGetNodes(graph, nullptr, &nodes), "cudaGraphGetNodes");
    checked(cudaGraphGetEdges(graph, nullptr, nullptr, &edges), "cudaGraphGetEdges count");
    require(nodes == 2 && edges == 1, "graph must contain two nodes and one edge");
    cudaGraphNode_t from{}, to{};
    checked(cudaGraphGetEdges(graph, &from, &to, &edges), "cudaGraphGetEdges lineage");
    require(edges == 1 && from == a && to == b, "graph edge is not A to B");
}

word replay(std::ostream& wire) {
    const Buffer panel_x(count * case_count), panel_y(batch * case_count);
    const Buffer input(count), labels(batch), first(count), second(batch);
    cudaStream_t stream{};
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    CUcontext runtime_context{}, stream_context{};
    checked(cuCtxGetCurrent(&runtime_context), "cuCtxGetCurrent");
    checked(cuStreamGetCtx(reinterpret_cast<CUstream>(stream), &stream_context), "cuStreamGetCtx");
    require(runtime_context && runtime_context == stream_context, "runtime-versus-driver-stream-context");
#ifdef E372_CUPTI
    probe_context = runtime_context;
    std::uint32_t context_id = 0, stream_id = 0;
    checked(cuptiGetContextId(runtime_context, &context_id), "cuptiGetContextId");
    checked(cuptiGetStreamIdEx(runtime_context, reinterpret_cast<CUstream>(stream), 0, &stream_id),
            "cuptiGetStreamIdEx");
    wire << "venue\t" << context_id << '\t' << stream_id << '\n';
#endif
    std::array<HostCase, case_count> expected;
    for (int i = 0; i < case_count; ++i) {
        expected[i] = host_case(width, i);
        checked(cudaMemcpy(panel_x.pointer + i * count, expected[i].inputs.data(),
                          count * sizeof(word), cudaMemcpyHostToDevice), "seed input");
        checked(cudaMemcpy(panel_y.pointer + i * batch, expected[i].labels.data(),
                          batch * sizeof(word), cudaMemcpyHostToDevice), "seed labels");
    }

    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    checked(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    const auto a = add_body(graph, nullptr, input.pointer, labels.pointer, first.pointer, count, batch, salt_a);
    const auto b = add_body(graph, a, labels.pointer, first.pointer, second.pointer, batch, count, salt_b);
    exact_graph(graph, a, b);
    cudaGraph_t template_graph = graph;
    cudaGraphNode_t template_a = a, template_b = b;
#ifndef E372_SOURCE_FIELDS
    lifecycle_phase = 1;
    const auto clone_result = cudaGraphClone(&template_graph, graph);
    lifecycle_phase = 0;
    checked(clone_result, "cudaGraphClone");
    checked(cudaGraphNodeFindInClone(&template_a, a, template_graph), "cudaGraphNodeFindInClone A");
    checked(cudaGraphNodeFindInClone(&template_b, b, template_graph), "cudaGraphNodeFindInClone B");
    require(template_graph != graph && template_a != template_b && template_a != a && template_a != b
            && template_b != a && template_b != b, "non-unique typed original-to-clone handles");
    exact_graph(template_graph, template_a, template_b);
#endif
    std::uint32_t original_id = 0, template_id = 0, executable_id = 0;
    std::uint64_t a_id = 0, b_id = 0, template_a_id = 0, template_b_id = 0;
    checked(cuptiGetGraphId(graph, &original_id), "cuptiGetGraphId original");
    checked(cuptiGetGraphNodeId(a, &a_id), "cuptiGetGraphNodeId original A");
    checked(cuptiGetGraphNodeId(b, &b_id), "cuptiGetGraphNodeId original B");
    checked(cuptiGetGraphId(template_graph, &template_id), "cuptiGetGraphId instantiated template");
    checked(cuptiGetGraphNodeId(template_a, &template_a_id), "cuptiGetGraphNodeId mapped template A");
    checked(cuptiGetGraphNodeId(template_b, &template_b_id), "cuptiGetGraphNodeId mapped template B");
    lifecycle_phase = 2;
    const auto instantiate_result = cudaGraphInstantiateWithFlags(&executable, template_graph, 0);
    lifecycle_phase = 0;
    checked(instantiate_result, "cudaGraphInstantiateWithFlags");
    checked(cuptiGetGraphExecId(executable, &executable_id), "cuptiGetGraphExecId");
    require(original_id && template_id && executable_id && a_id && b_id && a_id != b_id &&
            template_a_id && template_b_id && template_a_id != template_b_id, "typed identities missing");
    wire << "ids\t" << template_id << '\t' << executable_id << '\t' << template_a_id << '\t' << template_b_id
         << '\n';
    wire << "original\t" << original_id << '\t' << a_id << '\t' << b_id << '\n';
    wire << "template-link\tA\t" << a_id << '\t' << template_a_id << '\n';
    wire << "template-link\tB\t" << b_id << '\t' << template_b_id << '\n';
    wire << "resources";
    for (const auto& phase : resource_counts)
        for (const auto& n : phase) wire << '\t' << n.load();
    wire << '\n';
    wire << "shape\t2\t1\t24\t1\t128\t24576\t512\n";

    word fingerprint = 14695981039346656037ULL;
    std::vector<word> aout(count), bout(batch);
    for (int i = 0; i < case_count; ++i) {
        const unsigned id = 1 + 3 * i;
        stage_copy(id, input.pointer, panel_x.pointer + i * count, count * sizeof(word), stream);
        stage_copy(id + 1, labels.pointer, panel_y.pointer + i * batch, batch * sizeof(word), stream);
        operation(id + 2, [&] { return cudaGraphLaunch(executable, stream); });
        checked(cudaStreamSynchronize(stream), "cudaStreamSynchronize replay");
        checked(cudaMemcpy(aout.data(), first.pointer, count * sizeof(word), cudaMemcpyDeviceToHost), "read expected A");
        checked(cudaMemcpy(bout.data(), second.pointer, batch * sizeof(word), cudaMemcpyDeviceToHost), "read expected B");
        require(aout == expected[i].first && bout == expected[i].second, "generated CPU/GPU output mismatch");
        fingerprint = mix_words(mix_words(fingerprint, aout), bout);
        wire << "replay\t" << i << '\t' << id << '\t' << id + 1 << '\t' << id + 2 << '\n';
    }

    checked(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
    if (template_graph != graph) checked(cudaGraphDestroy(template_graph), "cudaGraphDestroy clone");
    checked(cudaGraphDestroy(graph), "cudaGraphDestroy original");
    checked(cudaStreamDestroy(stream), "cudaStreamDestroy");
    return fingerprint;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "usage: probe_e372 PRIVATE_WIRE");
        std::ostringstream wire;
        wire << "lane\tdriver\n";
#ifdef E372_SOURCE_FIELDS
        constexpr int expected_runtime = 13040;
        static_assert(CUDART_VERSION == expected_runtime, "CUDA 13.4 runtime headers required");
        wire << "lineage-mode\tfields134\n";
#else
        constexpr int expected_runtime = 12080;
        static_assert(CUDART_VERSION == expected_runtime, "CUDA 12.8 runtime headers required");
        wire << "lineage-mode\tclone128\n";
#endif
#ifdef E372_CUPTI
        CUpti_SubscriberHandle subscriber{};
        checked(cuptiSubscribe(&subscriber, api_callback, nullptr), "cuptiSubscribe");
        checked(cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API), "cuptiEnableDomain runtime");
        checked(cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API), "cuptiEnableDomain driver");
        const CUpti_CallbackId graph_callbacks[] = {
            CUPTI_CBID_RESOURCE_GRAPH_CLONED, CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED,
            CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED,
        };
        for (const auto cbid : graph_callbacks)
            checked(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, cbid), "cuptiEnableCallback graph");
        checked(cuptiActivityRegisterCallbacks(buffer_request, buffer_complete), "cuptiActivityRegisterCallbacks");
        for (auto kind : kinds) checked(cuptiActivityEnable(kind), "cuptiActivityEnable");
        std::uint32_t version = 0;
        checked(cuptiGetVersion(&version), "cuptiGetVersion");
#ifndef E372_SOURCE_FIELDS
        static_assert(CUPTI_API_VERSION == 26, "CUPTI 12.8 activity ABI required");
#endif
        require(version == CUPTI_API_VERSION, "loaded CUPTI API version disagrees with pinned headers");
        wire << "mode\ttrace\t" << version << '\n';
        wire << "abi\t" << CUPTI_API_VERSION << '\t' << version << '\n';
#else
        wire << "mode\tcontrol\t0\n";
#endif

        int available = 0, runtime = 0;
        checked(cuInit(0), "cuInit");
        int driver_version = 0;
        checked(cuDriverGetVersion(&driver_version), "cuDriverGetVersion");
        require(driver_version >= expected_runtime, "active driver below the fixed API compatibility floor");
        wire << "driver-api\t" << driver_version << '\n';
        checked(cudaGetDeviceCount(&available), "cudaGetDeviceCount");
        checked(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
        require(available == 1 && runtime == expected_runtime, "requires a single device on the pinned runtime");
        cudaDeviceProp props{};
        checked(cudaGetDeviceProperties(&props, 0), "cudaGetDeviceProperties");
        require(std::string(props.name) == "NVIDIA L4", "registered GPU is NVIDIA L4");
        wire << "device\t" << props.name << '\t' << runtime << '\t' << width << '\n';

        const auto fingerprint = replay(wire);
        wire << "endpoint\t" << case_count << '\t' << case_count * (count + batch)
             << '\t' << std::hex << std::setw(16) << std::setfill('0') << fingerprint << std::dec << '\n';
#ifdef E372_CUPTI
        checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize final");
        checked(cuptiActivityFlushAll(0), "cuptiActivityFlushAll completed");
        for (auto kind : kinds) checked(cuptiActivityDisable(kind), "cuptiActivityDisable");
        checked(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "cuptiActivityFlushAll");
        std::size_t remaining_loss = 0;
        checked(cuptiActivityGetNumDroppedRecords(nullptr, 0, &remaining_loss), "cuptiActivityGetNumDroppedRecords global");
        dropped += remaining_loss;
        checked(cuptiEnableDomain(0, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API), "cuptiEnableDomain runtime off");
        checked(cuptiEnableDomain(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API), "cuptiEnableDomain driver off");
        for (const auto cbid : graph_callbacks)
            checked(cuptiEnableCallback(0, subscriber, CUPTI_CB_DOMAIN_RESOURCE, cbid), "cuptiDisableCallback graph");
        checked(cuptiUnsubscribe(subscriber), "cuptiUnsubscribe");
        wire << "loss\t" << dropped.load() << '\t' << callback_error.load() << '\t' << buffers_delivered.load() << '\n';
        const std::lock_guard<std::mutex> lock(records_mutex);
        for (const auto& row : records) wire << row << '\n';
#endif
        std::ofstream output(argv[1]);
        output << wire.str();
        output.close();
        require(static_cast<bool>(output), "cannot write completed private wire");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "E372\t" << error.what() << '\n';
        return 2;
    }
}
