// Uniform population count (`UPOPC` -> `POPC`), register and immediate forms.
// `k_upopc_u32` exercises a single `UPOPC`; `k_upopc_pair` exercises two back-to-back `UPOPC`s;
// `k_upopc_imm` compiles `UPOPC` of `x` (which `make_upopc_imm.py` replaces with immediate
// `0xf0001234` in `k_upopc.imm.sm75.cubin`).

#include <stdint.h>

extern "C" __global__ void k_upopc_u32(
    int32_t* out, const int32_t* __restrict__ table, int n, uint32_t mask)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int pc = __popc((uint32_t)(gridDim.x + mask));
    const int32_t* row = table + (pc & 31);
    int32_t sum = 0;
    for (int i = 0; i <= (pc & 7); ++i) {
        sum += __ldcg(row + i);
    }
    if (tid < n) {
        out[tid] = sum + table[tid & 255];
    }
}

extern "C" __global__ void k_upopc_pair(
    int32_t* out, const int32_t* __restrict__ table, int n, uint32_t mask)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t x = (uint32_t)gridDim.x * 5u ^ mask;
    int a = __popc(x);
    int b = __popc(~x);
    const int32_t* p = table + ((a & 15) + (b & 15));
    int32_t acc = 0;
    for (int i = 0; i <= (a & 7); ++i) {
        acc += __ldcg(p + i);
    }
    if (tid < n) {
        out[tid] = acc + table[tid & 255];
    }
}

extern "C" __global__ void k_upopc_imm(
    int32_t* out, const int32_t* __restrict__ table, int n, uint32_t x)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int pc;
    asm("popc.b32 %0, %1;" : "=r"(pc) : "r"(x));
    const int32_t* p = table + (pc & 31);
    int32_t acc = 0;
    for (int i = 0; i <= (pc & 7); ++i) {
        acc += __ldcg(p + i);
    }
    if (tid < n) {
        out[tid] = acc + table[tid & 255];
    }
}
