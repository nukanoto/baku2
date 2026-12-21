// Thin C ABI runtime wrappers: CUDA memory/streams/graphs and cuBLAS handles.
// All functions are callable from Rust via kernels/baku2_cuda.h.

#include "baku2_cuda.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <string>

namespace {

thread_local std::string g_last_error;

int record_cuda(cudaError_t err) {
    if (err != cudaSuccess) {
        g_last_error = cudaGetErrorString(err);
        return static_cast<int>(err);
    }
    return 0;
}

int record_cublas(cublasStatus_t st) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "cuBLAS error %d", static_cast<int>(st));
        g_last_error = buf;
        return static_cast<int>(st);
    }
    return 0;
}

}  // namespace

extern "C" {

int baku2_cuda_device_count(int* count) {
    if (count == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return record_cuda(cudaGetDeviceCount(count));
}

int baku2_cuda_set_device(int device_id) {
    return record_cuda(cudaSetDevice(device_id));
}

int baku2_cuda_malloc(void** ptr, size_t bytes) {
    if (ptr == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    if (bytes == 0) {
        *ptr = nullptr;
        return 0;
    }
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        *ptr = nullptr;
        return record_cuda(err);
    }
    *ptr = p;
    return 0;
}

int baku2_cuda_free(void* ptr) {
    if (ptr == nullptr) return 0;
    return record_cuda(cudaFree(ptr));
}

int baku2_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return record_cuda(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return record_cuda(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return record_cuda(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_cuda_memset(void* ptr, int value, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (ptr == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return record_cuda(cudaMemsetAsync(
        ptr, value, bytes, reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_stream_create(void** stream) {
    if (stream == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        *stream = nullptr;
        return record_cuda(err);
    }
    *stream = reinterpret_cast<void*>(s);
    return 0;
}

int baku2_stream_destroy(void* stream) {
    if (stream == nullptr) return 0;
    return record_cuda(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_stream_sync(void* stream) {
    return record_cuda(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_cublas_create(void** handle) {
    if (handle == nullptr) return static_cast<int>(CUBLAS_STATUS_INVALID_VALUE);
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        *handle = nullptr;
        return record_cublas(st);
    }
    *handle = reinterpret_cast<void*>(h);
    return 0;
}

int baku2_cublas_destroy(void* handle) {
    if (handle == nullptr) return 0;
    return record_cublas(cublasDestroy(reinterpret_cast<cublasHandle_t>(handle)));
}

int baku2_cublas_set_stream(void* handle, void* stream) {
    if (handle == nullptr) return static_cast<int>(CUBLAS_STATUS_INVALID_VALUE);
    return record_cublas(cublasSetStream(
        reinterpret_cast<cublasHandle_t>(handle), reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_graph_begin_capture(void* stream) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (s == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return record_cuda(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
}

int baku2_graph_end_capture(void* stream, void** graph_exec) {
    if (graph_exec == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (s == nullptr) return static_cast<int>(cudaErrorInvalidValue);

    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(s, &graph);
    if (err != cudaSuccess) {
        *graph_exec = nullptr;
        return record_cuda(err);
    }

    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        *graph_exec = nullptr;
        return record_cuda(err);
    }
    *graph_exec = reinterpret_cast<void*>(exec);
    return 0;
}

int baku2_graph_launch(void* graph_exec, void* stream) {
    if (graph_exec == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    return record_cuda(cudaGraphLaunch(
        reinterpret_cast<cudaGraphExec_t>(graph_exec), reinterpret_cast<cudaStream_t>(stream)));
}

int baku2_graph_destroy(void* graph_exec) {
    if (graph_exec == nullptr) return 0;
    return record_cuda(cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(graph_exec)));
}

const char* baku2_cuda_last_error_string(void) {
    return g_last_error.empty() ? "no CUDA error" : g_last_error.c_str();
}

}  // extern "C"
