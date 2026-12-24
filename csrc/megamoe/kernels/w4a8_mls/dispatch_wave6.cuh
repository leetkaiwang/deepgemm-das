// gfx938 C256 decode dispatch, shared by the standalone and persistent kernels.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace wave6 {
constexpr int H = 5120, K = 6, E = 384, Rows = 1536, MaxLocal = 48;
constexpr int GroupWidth = 8;
#ifdef DG_WAVE6_FUSED
constexpr int MaxExperts = 448;
#else
constexpr int MaxExperts = E;
#endif
// Each source contributes at most 192 distinct rows per physical expert.
__host__ __device__ constexpr int slot_rows(int experts) {
#ifdef DG_WAVE6_FUSED
    return experts <= 14 ? 32 * 192 : (experts == 24 ? 16 * 192 : Rows);
#else
    return Rows;
#endif
}
constexpr int Threads = 256, MaxTiles = slot_rows(12) * K / 16 + MaxLocal;
static_assert(MaxTiles < (1 << 14), "dense tile index overlaps group tag");
static_assert((MaxTiles + 3) / 4 + MaxLocal < 1024, "full-group prefix overflow");
using u32 = uint32_t;
// All ranks sharing an inbox must use the same layout. The compact-control
// build keeps the tuned payload offset and changes only the counter stride.
#if defined(DG_WAVE6_TUNED)
constexpr int CounterArea = MaxLocal * 256;
#if DG_WAVE6_AGG == 2
constexpr int CounterStride = 32;
#elif DG_WAVE6_AGG == 1 || defined(DG_WAVE6_COMPACT_CONTROL)
constexpr int CounterStride = 1;
#else
constexpr int CounterStride = 64;  // uint32_t words
#endif
#else
constexpr int CounterArea = MaxLocal * 4;
constexpr int CounterStride = 1;
#endif

struct alignas(256) Peer {
    u32 counts[CounterArea / sizeof(u32)], arrivals;
    __host__ __device__ u32* counter(int expert) {
        return counts + expert * CounterStride;
    }
    __host__ __device__ static size_t bytes(int experts) {
        return sizeof(Peer) + size_t(experts) * slot_rows(experts) * (H + 16);
    }
    __host__ __device__ int8_t* data() {
        return reinterpret_cast<int8_t*>(this) + sizeof(Peer);
    }
    __host__ __device__ uint4* meta(int experts) {
        return reinterpret_cast<uint4*>(data() + size_t(experts) * slot_rows(experts) * H);
    }
};
static_assert(sizeof(Peer) == (CounterArea + 4 + 255) / 256 * 256, "IPC header alignment");
static_assert(MaxLocal * CounterStride * sizeof(u32) <= CounterArea, "Invalid counter stride");

#if DG_WAVE6_AGG
#if !defined(DG_WAVE6_TUNED) || DG_WAVE6_AGG < 1 || DG_WAVE6_AGG > 3
#error "Use DG_WAVE6_TUNED and DG_WAVE6_AGG=1, 2 or 3"
#endif
struct RankReservation;
#endif
struct Input {
#if DG_WAVE6_AGG
    RankReservation* ws;
#endif
    int8_t* data;
    uint2* scale_sum;    // FP32 scale bits and signed INT8 row sum
#ifdef DG_WAVE6_FUSED
    int64_t* ids;  // MLS preprocess stores signed 64-bit expert indices
#else
    int* ids;
#endif
    u32* weights;        // FP32 routing weight bits
    Peer** peers;
#ifdef DG_WAVE6_FUSED
    int epr;
#endif
};
struct Tile {
    u32 expert, input_row, valid;  // compact output offset = tile index * 16
};
struct Plan {
    u32 producers_done, ready, overflow, tiles, groups, rows;
    u32 counts[MaxLocal], tile_end[MaxLocal];
    Tile dense[MaxTiles];
    u32 work[MaxTiles];  // (first dense tile << 2) | (number of M16 tiles - 1)
};

__device__ __forceinline__ void drain() {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __threadfence_system();
    return;
}

#if defined(DG_WAVE6_TUNED)
#if DG_WAVE6_AGG
#include "dispatch_wave6_aggregated.cuh"
#endif
#include "dispatch_wave6_send.cuh"
#else
// One group of six lanes reserves the six expert slots in one vector atomic.
// A wave reads the activation once, then broadcasts one destination at a time.
__device__ __forceinline__ void send(Input in, int rank, int ep, int lane) {
    const int producers = int(gridDim.x) - 1;
    const int experts = ep == 8 ? 48 : 24;
    const int first = int(blockIdx.x) - 1 + (int(threadIdx.x) / 64) * producers;
    for (int token = first; token < (ep == 8 ? 192 : 96); token += producers * (Threads / 64)) {
        const int pair = token * K + lane;
        int expert = lane < K ? in.ids[pair] : -1;
        const bool valid = unsigned(expert) < E;
        const u32 owner16 = (valid ? unsigned(expert) : 0u) / 24u;
        const int dst = ep == 8 ? (owner16 >> 1) : owner16;
        Peer* peer = in.peers[dst];
        const int local = expert - dst * experts;
        u32 slot = ~0u;
        if (valid) {
            slot = __hip_atomic_fetch_add(peer->counter(local), 1u,
                                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        // The five source loads are independent of the returned slot.
        typedef u32 Vec __attribute__((ext_vector_type(4)));
        Vec part[5];
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            auto addr = in.data + token * H + lane * 16 + i * 1024;
            asm volatile("global_load_dwordx4 %0, %1, off glc" : "=v"(part[i]) : "v"(addr) : "memory");
        }
        const u32 row = slot < Rows ? local * Rows + slot : ~0u;
        if (row != ~0u) {
            uint2 sf = in.scale_sum[token];
            peer->meta(experts)[row] = make_uint4(sf.x, sf.y, in.weights[pair],
                                                   (rank << 22) | (token << 5) | lane);
        }
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            u32 target = __builtin_amdgcn_readlane(row, k);
            uintptr_t p = reinterpret_cast<uintptr_t>(peer);
            uintptr_t base = u32(__builtin_amdgcn_readlane(u32(p), k)) |
                             (uintptr_t(u32(__builtin_amdgcn_readlane(u32(p >> 32), k))) << 32);
            if (target != ~0u) {
                auto out = reinterpret_cast<Peer*>(base)->data() + size_t(target) * H + lane * 16;
                #pragma unroll
                for (int i = 0; i < 5; ++i) {
                    asm volatile("global_store_dwordx4 %0, %1, off glc slc"
                                 :: "v"(out + i * 1024), "v"(part[i]) : "memory");
                }
            }
        }
        drain();
        // Keep all five source vectors live through the store drain. DTK otherwise
        // reuses a just-stored VGPR for the next address on the last destination.
        asm volatile("" :: "v"(part[0]), "v"(part[1]), "v"(part[2]),
                           "v"(part[3]), "v"(part[4]) : "memory");
    }
    return;
}

#endif

__device__ __forceinline__ u32 scan(u32 x, int lane) {
    #pragma unroll
    for (int step = 1; step < 64; step *= 2) {
        u32 add = __shfl_up(x, step, 64);
        if (lane >= step) x += add;
    }
    return x;
}

// One owner wave per rank. Only descriptor order changes, never the pushed rows.
__device__ __forceinline__ void append_batch(Plan* plan, int rank, int experts, int lane,
                                             u32 n, bool arrived, u32& ntotal, u32& ngroup, u32& nrows) {
    u32 tiles = (n + 15) / 16;
    u32 tile_end = scan(tiles, lane);
    u32 first = ntotal + tile_end - tiles;
    u32 total_rows = scan(n, lane);
    // Stable wide-first queue. Each 10-bit field counts groups, not individual routes.
    u32 full = tiles / 4, tail = tiles % 4;
    u32 hist = full + ((tail == 3) << 10) + ((tail == 2) << 20);
    u32 prefix = scan(hist, lane) - hist;
    u32 totals = __shfl(prefix + hist, 63, 64);
    u32 singles = scan(tail == 1, lane);
    u32 n4 = totals & 1023, n3 = (totals >> 10) & 1023, n2 = totals >> 20;
    u32 n1 = __shfl(singles, 63, 64);
    u32 nt = __shfl(tile_end, 63, 64), nr = __shfl(total_rows, 63, 64);
    if (arrived) {
        plan->counts[lane] = n;
        plan->tile_end[lane] = ntotal + tile_end;
#if defined(DG_WAVE6_TUNED)
        #pragma unroll 1
#endif
        for (u32 t = 0; t < tiles; ++t) {
            plan->dense[first + t] = {u32(rank * experts + lane), u32(lane * slot_rows(experts) + t * 16),
                                     min(16u, n - t * 16)};
        }
#if defined(DG_WAVE6_TUNED)
        #pragma unroll 1
#endif
        for (u32 g = 0; g < full; ++g) {
            u32 tag = 0;
#ifdef DG_WAVE6_FUSED
            if (g < (n / 64 / GroupWidth) * GroupWidth) tag = 1 + g % GroupWidth;
#endif
            plan->work[ngroup + (prefix & 1023) + g] =
                (tag << 16) | ((first + 4 * g) << 2) | 3;
        }
        if (tail) {
            u32 index = tail == 3 ? n4 + ((prefix >> 10) & 1023) :
                        tail == 2 ? n4 + n3 + (prefix >> 20) : n4 + n3 + n2 + singles - 1;
            plan->work[ngroup + index] = ((first + 4 * full) << 2) | (tail - 1);
        }
    }
    ntotal += nt;
    ngroup += n4 + n3 + n2 + n1;
    nrows += nr;
}

__device__ __forceinline__ void finalize(Peer* recv, Plan* plan, int rank, int ep, int lane) {
    int experts = ep == 8 ? 48 : 24;
    u32 n = lane < experts ? __hip_atomic_exchange(recv->counter(lane), 0u,
                      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) : 0u;
    bool overflow = __any(n > Rows);
    if (overflow) n = 0;
    u32 nt = 0, ng = 0, nr = 0;
    append_batch(plan, rank, experts, lane, n, lane < experts, nt, ng, nr);
    if (!lane) {
        plan->rows = nr;
        plan->overflow = overflow;
        plan->tiles = nt;
        plan->groups = ng;
    }
    drain();
    if (!lane) __hip_atomic_store(&plan->ready, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    return;
}

#ifdef DG_WAVE6_FUSED
constexpr u32 Closed = 1u << 31;

// Low 16 bits count reservations. High 16 bits count sources whose stores
// are globally visible, including explicit completions for empty sources.
// Only the owner writes descriptors. Each published prefix is immutable.
__device__ __forceinline__ void stream_dispatch(Input in, Plan* plan, int rank, int ep, int tokens) {
    const int lane = threadIdx.x;
    if (blockIdx.x) {
        send(in, rank, ep, lane & 63, true, tokens);
        return;
    }
    if (lane >= 64) return;
    const int width = in.epr;
    bool pending = lane < width;
    u32 nt = 0, ng = 0, nr = 0;
    auto inbox = in.peers[rank];
    while (true) {
        u32 word = pending ? __hip_atomic_load(inbox->counter(lane), __ATOMIC_ACQUIRE,
                                               __HIP_MEMORY_SCOPE_SYSTEM) : 0u;
        bool arrived = pending && (word >> 16) == u32(ep);
        if (!__any(arrived)) {
            __builtin_amdgcn_s_sleep(1);
            continue;
        }
        if (arrived) {
            if ((word & 0xffff) > slot_rows(width)) __builtin_trap();
            __hip_atomic_store(inbox->counter(lane), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            pending = false;
        }
        bool closed = !__any(pending);
        append_batch(plan, rank, width, lane, arrived ? word & 0xffff : 0u, arrived, nt, ng, nr);
        if (closed && !lane) {
            plan->tiles = nt;
            plan->groups = ng;
            plan->rows = nr;
        }
        drain();
        if (!lane) __hip_atomic_store(&plan->ready, ng | (closed ? Closed : 0u),
                                      __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (closed) return;
    }
}
#endif

// Each replay starts after all ranks have consumed the previous plan.
// CTA zero handles completion. Aggregated senders also synchronize during counting.
__device__ __forceinline__ void dispatch_body(Input in, Plan* plan, int rank, int ep) {
    const int tid = threadIdx.x;
    if (blockIdx.x != 0) {
        send(in, rank, ep, tid & 63);
        __syncthreads();
        if (tid == 0) __hip_atomic_fetch_add(&plan->producers_done, 1u,
                                             __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    if (tid >= 64) return;
    if (!tid) {
        __hip_atomic_store(&plan->ready, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&plan->producers_done, __ATOMIC_ACQUIRE,
                          __HIP_MEMORY_SCOPE_AGENT) != gridDim.x - 1) __builtin_amdgcn_s_sleep(1);
        __hip_atomic_store(&plan->producers_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (tid < ep) __hip_atomic_fetch_add(&in.peers[tid]->arrivals, 1u,
                                         __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#if DG_WAVE6_AGG
    reset_rank(in.ws, tid);
#endif
    Peer* recv = in.peers[rank];
    if (!tid) {
        while (__hip_atomic_load(&recv->arrivals, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) != unsigned(ep)) __builtin_amdgcn_s_sleep(1);
        __hip_atomic_store(&recv->arrivals, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    drain();
    finalize(recv, plan, rank, ep, tid);
}
#ifndef DG_WAVE6_FUSED
extern "C" __global__ __launch_bounds__(Threads)
void dispatch_wave6(Input in, Plan* plan, int rank, int ep) {
    dispatch_body(in, plan, rank, ep);
}
#endif
} // namespace wave6
