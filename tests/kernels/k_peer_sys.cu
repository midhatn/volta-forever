// Cross-GPU system-scope (.sys) release/acquire memory-ordering test kernels.
#include <stdint.h>

extern "C" __global__ void peer_sys_produce(
    uint32_t* __restrict__ remote_buf,
    const uint32_t* __restrict__ local_src,
    int n,
    uint32_t* __restrict__ remote_flag,
    uint32_t epoch) {
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    for (int i = tid; i < n; i += stride) {
        remote_buf[i] = local_src[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(remote_flag), "r"(epoch) : "memory");
    }
}

extern "C" __global__ void peer_sys_consume(
    uint32_t* local_buf,
    const uint32_t* expected,
    int n,
    const uint32_t* local_flag,
    uint32_t epoch,
    uint32_t* err_count) {
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;
    __shared__ uint32_t s_timed_out;
    __shared__ uint32_t s_err[256];

    if (tid == 0) {
        uint64_t t0 = clock64();
        uint32_t val = 0u;
        uint32_t timed_out = 0u;
        while (true) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(local_flag) : "memory");
            if (val >= epoch) break;
            if ((uint64_t)(clock64() - t0) > 2000000000ULL) {
                timed_out = 1u;
                break;
            }
        }
        s_timed_out = timed_out;
    }
    __syncthreads();

    uint32_t local_err = 0u;
    if (s_timed_out == 0u) {
        for (int i = tid; i < n; i += stride) {
            uint32_t got = *((volatile const uint32_t*)&local_buf[i]);
            if (got != expected[i]) {
                local_err++;
            }
        }
    } else if (tid == 0) {
        local_err = 1000000u;
    }
    s_err[tid] = local_err;
    __syncthreads();

    for (int w = (int)blockDim.x / 2; w > 0; w >>= 1) {
        if (tid < w) {
            s_err[tid] += s_err[tid + w];
        }
        __syncthreads();
    }
    if (tid == 0 && s_err[0] != 0u) {
        *err_count += s_err[0];
    }
}
