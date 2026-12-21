// Minimal CUDA Driver API runner (loads PTX compiled by clang++ -x cuda --cuda-gpu-arch=sm_89)
// Also works as a reference harness for both baseline and Slice-Bipartite solvers.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUdeviceptr = uint64_t;
using CUstream = void*;
using CUevent = void*;

struct CudaDriver {
    void* lib = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuModuleGetGlobal)(CUdeviceptr*, size_t*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;

    void check(CUresult r, const char* msg) {
        if (r != 0) {
            const char* s = "unknown";
            if (cuGetErrorString) cuGetErrorString(r, &s);
            fprintf(stderr, "CUDA error %d (%s) at %s\n", r, s, msg);
            exit(1);
        }
    }

    bool init(int dev_id = 0) {
        lib = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY);
        if (!lib) { fprintf(stderr, "Failed to dlopen libcuda.so\n"); return false; }
        #define LOAD(fn, sym) fn = reinterpret_cast<decltype(fn)>(dlsym(lib, sym)); if (!fn) { fprintf(stderr, "Missing %s\n", sym); return false; }
        LOAD(cuInit, "cuInit");
        LOAD(cuDeviceGet, "cuDeviceGet");
        LOAD(cuDeviceGetName, "cuDeviceGetName");
        LOAD(cuCtxCreate, "cuCtxCreate_v2");
        LOAD(cuModuleLoadDataEx, "cuModuleLoadDataEx");
        LOAD(cuModuleGetFunction, "cuModuleGetFunction");
        LOAD(cuModuleGetGlobal, "cuModuleGetGlobal_v2");
        LOAD(cuMemAlloc, "cuMemAlloc_v2");
        LOAD(cuMemFree, "cuMemFree_v2");
        LOAD(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
        LOAD(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
        LOAD(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
        LOAD(cuMemsetD32, "cuMemsetD32_v2");
        LOAD(cuLaunchKernel, "cuLaunchKernel");
        LOAD(cuCtxSynchronize, "cuCtxSynchronize");
        LOAD(cuStreamCreate, "cuStreamCreate");
        LOAD(cuStreamDestroy, "cuStreamDestroy_v2");
        LOAD(cuStreamSynchronize, "cuStreamSynchronize");
        LOAD(cuStreamWaitEvent, "cuStreamWaitEvent");
        LOAD(cuEventCreate, "cuEventCreate");
        LOAD(cuEventDestroy, "cuEventDestroy_v2");
        LOAD(cuEventRecord, "cuEventRecord");
        LOAD(cuFuncSetAttribute, "cuFuncSetAttribute");
        LOAD(cuGetErrorString, "cuGetErrorString");
        #undef LOAD
        check(cuInit(0), "cuInit");
        CUdevice dev;
        check(cuDeviceGet(&dev, dev_id), "cuDeviceGet");
        char name[128];
        check(cuDeviceGetName(name, sizeof(name), dev), "cuDeviceGetName");
        fprintf(stderr, "GPU[%d]: %s\n", dev_id, name);
        CUcontext ctx;
        check(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate");
        return true;
    }

    CUmodule load_ptx(const std::string& path) {
        std::ifstream f(path);
        if (!f) { fprintf(stderr, "Cannot open PTX %s\n", path.c_str()); exit(1); }
        std::stringstream ss; ss << f.rdbuf();
        std::string ptx = ss.str();
        char errlog[8192] = {0};
        int opts[2] = { 5 /* ERROR_LOG_BUFFER */, 6 /* ERROR_LOG_BUFFER_SIZE_BYTES */ };
        void* vals[2] = { errlog, (void*)(size_t)sizeof(errlog) };
        CUmodule mod;
        CUresult r = cuModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals);
        if (r != 0) {
            fprintf(stderr, "PTX JIT error (%d):\n%s\n", r, errlog);
            exit(1);
        }
        return mod;
    }
};
