// peer-sys-order: verify bidirectional cross-GPU P2P .sys release/acquire ordering through the
// CUDA driver API against native sm_70 cubin, VF-retargeted PTX, and VF-translated cubin.
//
// usage: peer-sys-order MODULE_FILE
// Exit 0 on pass, 77 when fewer than 2 P2P-capable GPUs are visible, non-zero on failure.
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUstream_st* CUstream;
typedef unsigned long long CUdeviceptr;

enum {
    CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704,
};

static void* lib;
#define SYM(ret, name, ...) static ret (*name)(__VA_ARGS__)
SYM(CUresult, cuInit, unsigned);
SYM(CUresult, cuDeviceGetCount, int*);
SYM(CUresult, cuDeviceGet, CUdevice*, int);
SYM(CUresult, cuDeviceCanAccessPeer, int*, CUdevice, CUdevice);
SYM(CUresult, cuDevicePrimaryCtxRetain, CUcontext*, CUdevice);
SYM(CUresult, cuDevicePrimaryCtxRelease_v2, CUdevice);
SYM(CUresult, cuCtxSetCurrent, CUcontext);
SYM(CUresult, cuCtxSynchronize, void);
SYM(CUresult, cuCtxEnablePeerAccess, CUcontext, unsigned);
SYM(CUresult, cuModuleLoadData, CUmodule*, const void*);
SYM(CUresult, cuModuleUnload, CUmodule);
SYM(CUresult, cuModuleGetFunction, CUfunction*, CUmodule, const char*);
SYM(CUresult, cuMemAlloc_v2, CUdeviceptr*, size_t);
SYM(CUresult, cuMemFree_v2, CUdeviceptr);
SYM(CUresult, cuMemsetD32_v2, CUdeviceptr, unsigned int, size_t);
SYM(CUresult, cuMemcpyHtoD_v2, CUdeviceptr, const void*, size_t);
SYM(CUresult, cuMemcpyDtoH_v2, void*, CUdeviceptr, size_t);
SYM(CUresult, cuStreamCreate, CUstream*, unsigned);
SYM(CUresult, cuStreamDestroy_v2, CUstream);
SYM(CUresult, cuStreamSynchronize, CUstream);
SYM(CUresult, cuLaunchKernel, CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
    CUstream, void**, void**);
SYM(CUresult, cuGetErrorName, CUresult, const char**);

static void* sym(const char* name) {
    void* p = dlsym(lib, name);
    if (!p) {
        fprintf(stderr, "missing symbol %s\n", name);
        exit(2);
    }
    return p;
}

static const char* ename(CUresult r) {
    const char* s = "?";
    cuGetErrorName(r, &s);
    return s ? s : "?";
}

#define CK(call)                                                               \
    do {                                                                       \
        CUresult r_ = (call);                                                  \
        if (r_) {                                                              \
            fprintf(stderr, "FAIL %s -> %d %s\n", #call, r_, ename(r_));       \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void fill_pattern(uint32_t* buf, int n, uint32_t epoch) {
    for (int i = 0; i < n; i++) {
        buf[i] = (epoch * 1664525u) ^ ((uint32_t)i * 2654435761u);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: peer-sys-order MODULE_FILE\n");
        return 2;
    }
    const char* path = argv[1];
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        return 2;
    }
    fseek(fp, 0, SEEK_END);
    long size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char* image = calloc((size_t)size + 1, 1);
    if (!image || fread(image, 1, (size_t)size, fp) != (size_t)size) {
        perror("read");
        free(image);
        return 2;
    }
    fclose(fp);

    const char* libname = getenv("DRVRUN_LIBCUDA") ? getenv("DRVRUN_LIBCUDA") : "libcuda.so.1";
    lib = dlopen(libname, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) {
        fprintf(stderr, "dlopen %s: %s\n", libname, dlerror());
        free(image);
        return 2;
    }
#define LOAD(name) name = sym(#name)
    LOAD(cuInit);
    LOAD(cuDeviceGetCount);
    LOAD(cuDeviceGet);
    LOAD(cuDeviceCanAccessPeer);
    LOAD(cuDevicePrimaryCtxRetain);
    LOAD(cuDevicePrimaryCtxRelease_v2);
    LOAD(cuCtxSetCurrent);
    LOAD(cuCtxSynchronize);
    LOAD(cuCtxEnablePeerAccess);
    LOAD(cuModuleLoadData);
    LOAD(cuModuleUnload);
    LOAD(cuModuleGetFunction);
    LOAD(cuMemAlloc_v2);
    LOAD(cuMemFree_v2);
    LOAD(cuMemsetD32_v2);
    LOAD(cuMemcpyHtoD_v2);
    LOAD(cuMemcpyDtoH_v2);
    LOAD(cuStreamCreate);
    LOAD(cuStreamDestroy_v2);
    LOAD(cuStreamSynchronize);
    LOAD(cuLaunchKernel);
    LOAD(cuGetErrorName);

    CK(cuInit(0));
    int count = 0;
    CK(cuDeviceGetCount(&count));
    if (count < 2) {
        printf("SKIP peer-sys-order: need >= 2 GPUs (found %d)\n", count);
        free(image);
        return 77;
    }

    CUdevice dev[2];
    CUcontext ctx[2];
    CUmodule mod[2];
    CUfunction f_prod[2], f_cons[2];
    CUstream stream[2];
    CUdeviceptr d_src[2], d_recv[2], d_exp[2], d_flag[2], d_err[2];

    for (int d = 0; d < 2; d++) {
        CK(cuDeviceGet(&dev[d], d));
    }
    for (int d = 0; d < 2; d++) {
        int can = 0;
        CK(cuDeviceCanAccessPeer(&can, dev[d], dev[1 - d]));
        if (!can) {
            printf("SKIP peer-sys-order: no P2P access %d -> %d\n", d, 1 - d);
            free(image);
            return 77;
        }
    }

    const int n_words = 262144;  /* 1 MiB */
    const size_t bytes = (size_t)n_words * sizeof(uint32_t);
    uint32_t* h_pat = malloc(bytes);
    if (!h_pat) {
        perror("malloc");
        free(image);
        return 2;
    }

    for (int d = 0; d < 2; d++) {
        CK(cuDevicePrimaryCtxRetain(&ctx[d], dev[d]));
        CK(cuCtxSetCurrent(ctx[d]));
        CK(cuModuleLoadData(&mod[d], image));
        CK(cuModuleGetFunction(&f_prod[d], mod[d], "peer_sys_produce"));
        CK(cuModuleGetFunction(&f_cons[d], mod[d], "peer_sys_consume"));
        CK(cuStreamCreate(&stream[d], 0));
        CK(cuMemAlloc_v2(&d_src[d], bytes));
        CK(cuMemAlloc_v2(&d_recv[d], bytes));
        CK(cuMemAlloc_v2(&d_exp[d], bytes));
        CK(cuMemAlloc_v2(&d_flag[d], sizeof(uint32_t)));
        CK(cuMemAlloc_v2(&d_err[d], sizeof(uint32_t)));
        CK(cuMemsetD32_v2(d_flag[d], 0u, 1));
        CK(cuMemsetD32_v2(d_err[d], 0u, 1));
        CK(cuCtxSynchronize());
    }

    for (int d = 0; d < 2; d++) {
        CK(cuCtxSetCurrent(ctx[d]));
        CUresult pr = cuCtxEnablePeerAccess(ctx[1 - d], 0);
        if (pr != 0 && pr != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
            fprintf(stderr, "FAIL cuCtxEnablePeerAccess(%d -> %d) -> %d %s\n", d, 1 - d, pr, ename(pr));
            return 1;
        }
    }

    const int n_epochs = 16;
    uint32_t epoch = 0;
    double elapsed_dir[2] = {0.0, 0.0};
    uint32_t errs[2] = {0u, 0u};

    for (int dir = 0; dir < 2; dir++) {
        const int src = dir;
        const int dst = 1 - dir;
        int n_arg = n_words;
        uint32_t ep_arg = 0;
        void* cons_args[] = {&d_recv[dst], &d_exp[dst], &n_arg, &d_flag[dst], &ep_arg, &d_err[dst]};
        void* prod_args[] = {&d_recv[dst], &d_src[src], &n_arg, &d_flag[dst], &ep_arg};

        /* Warmup once so lazy module adaptation finishes before timing loop */
        epoch++;
        ep_arg = epoch;
        fill_pattern(h_pat, n_words, epoch);
        CK(cuCtxSetCurrent(ctx[src]));
        CK(cuMemcpyHtoD_v2(d_src[src], h_pat, bytes));
        CK(cuCtxSynchronize());
        CK(cuCtxSetCurrent(ctx[dst]));
        CK(cuMemcpyHtoD_v2(d_exp[dst], h_pat, bytes));
        CK(cuMemsetD32_v2(d_recv[dst], 0xdeadbeefu, (size_t)n_words));
        CK(cuCtxSynchronize());

        /* Launch consumer first so it polls before producer begins P2P stores */
        CK(cuLaunchKernel(f_cons[dst], 1, 1, 1, 256, 1, 1, 0, stream[dst], cons_args, NULL));
        CK(cuCtxSetCurrent(ctx[src]));
        CK(cuLaunchKernel(f_prod[src], 1, 1, 1, 256, 1, 1, 0, stream[src], prod_args, NULL));
        CK(cuStreamSynchronize(stream[src]));
        CK(cuCtxSetCurrent(ctx[dst]));
        CK(cuStreamSynchronize(stream[dst]));

        double total_sec = 0.0;
        for (int iter = 0; iter < n_epochs; iter++) {
            epoch++;
            ep_arg = epoch;
            fill_pattern(h_pat, n_words, epoch);
            CK(cuCtxSetCurrent(ctx[src]));
            CK(cuMemcpyHtoD_v2(d_src[src], h_pat, bytes));
            CK(cuCtxSynchronize());
            CK(cuCtxSetCurrent(ctx[dst]));
            CK(cuMemcpyHtoD_v2(d_exp[dst], h_pat, bytes));
            CK(cuMemsetD32_v2(d_recv[dst], 0xdeadbeefu ^ epoch, (size_t)n_words));
            CK(cuCtxSynchronize());

            double t0 = seconds();
            CK(cuLaunchKernel(f_cons[dst], 1, 1, 1, 256, 1, 1, 0, stream[dst], cons_args, NULL));
            CK(cuCtxSetCurrent(ctx[src]));
            CK(cuLaunchKernel(f_prod[src], 1, 1, 1, 256, 1, 1, 0, stream[src], prod_args, NULL));
            CK(cuStreamSynchronize(stream[src]));
            CK(cuCtxSetCurrent(ctx[dst]));
            CK(cuStreamSynchronize(stream[dst]));
            total_sec += seconds() - t0;
        }
        elapsed_dir[dir] = total_sec;

        CK(cuCtxSetCurrent(ctx[dst]));
        CK(cuMemcpyDtoH_v2(&errs[dir], d_err[dst], sizeof(uint32_t)));
    }

    double avg_us_01 = (elapsed_dir[0] / (double)n_epochs) * 1e6;
    double avg_us_10 = (elapsed_dir[1] / (double)n_epochs) * 1e6;
    printf("peer-sys-order: 0->1 err=%u (%.1f us/epoch, %.2f GB/s) | 1->0 err=%u (%.1f us/epoch, %.2f GB/s)\n",
           errs[0], avg_us_01, (double)bytes / (elapsed_dir[0] / n_epochs) / 1e9,
           errs[1], avg_us_10, (double)bytes / (elapsed_dir[1] / n_epochs) / 1e9);

    for (int d = 0; d < 2; d++) {
        CK(cuCtxSetCurrent(ctx[d]));
        CK(cuStreamDestroy_v2(stream[d]));
        CK(cuMemFree_v2(d_src[d]));
        CK(cuMemFree_v2(d_recv[d]));
        CK(cuMemFree_v2(d_exp[d]));
        CK(cuMemFree_v2(d_flag[d]));
        CK(cuMemFree_v2(d_err[d]));
        CK(cuModuleUnload(mod[d]));
        CK(cuDevicePrimaryCtxRelease_v2(dev[d]));
    }
    free(h_pat);
    free(image);
    return (errs[0] || errs[1]) ? 1 : 0;
}
