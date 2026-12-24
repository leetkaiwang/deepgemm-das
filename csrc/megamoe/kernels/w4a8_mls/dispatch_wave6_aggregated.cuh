#pragma once
// Included within namespace wave6. 0 = direct, 1 = vector, 2/3 = distributed.
struct alignas(128) LocalCounter {
    u32 count;
};
struct alignas(256) RankReservation {
    LocalCounter counts[MaxExperts];
    int base[MaxExperts];  // -1 until this source has reserved its interval
    alignas(128) u32 count_done;
    u32 failed;   // Sticky. Discard the entire run if a progress bound trips.
};
static_assert(sizeof(LocalCounter) == 128 && offsetof(RankReservation, base) == MaxExperts * sizeof(LocalCounter),
              "rank scratch layout");

__device__ __forceinline__ void progress_failure(RankReservation* ws) {
    __hip_atomic_store(&ws->failed, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#ifdef DG_WAVE6_FUSED
    __builtin_trap();  // A lost producer cannot publish a complete expert.
#endif
}

// All dispatcher CTAs participate, including those with no input rows.
__device__ __forceinline__ void reserve_ranges(Peer* peer, int ep, RankReservation* ws,
                                                int wave, int lane, int width, bool early) {
    const int producers = int(gridDim.x) - 1;
    int cta = int(blockIdx.x) - 1;
    __syncthreads();
    if (!threadIdx.x) {
        __hip_atomic_fetch_add(&ws->count_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        #pragma unroll 1
        for (int left = 1 << 18; ; --left) {
            if (__hip_atomic_load(&ws->count_done, __ATOMIC_RELAXED,
                                  __HIP_MEMORY_SCOPE_AGENT) == producers) break;
            if (!left) { progress_failure(ws); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
#if DG_WAVE6_AGG == 1
    // One reservation wave in each of the first ep dispatcher CTAs.
    if (wave || cta >= ep || lane >= width) return;
    int dst = cta, local = lane;
#else
    // Interleave peers across CTAs. The scheduler chooses physical CUs.
    int worker = wave * producers + cta;
    if (worker >= E || lane) return;
    int dst = worker & (ep - 1);
    int local = worker >> (ep == 8 ? 3 : 4);
#endif
    int expert = dst * width + local;
    u32 count = __hip_atomic_load(&ws->counts[expert].count, __ATOMIC_RELAXED,
                                  __HIP_MEMORY_SCOPE_AGENT);
    if (count) {
        int base = __hip_atomic_fetch_add(peer->counter(local), count,
                                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (early) base &= 0xffff;
        __hip_atomic_store(&ws->base[expert], base, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (early) {
        // Empty sources must also contribute exactly one completion.
        __hip_atomic_fetch_add(peer->counter(local), 1u << 16,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ __forceinline__ u32 get_base(RankReservation* ws, int expert) {
    // Use a coherent device load on each retry, acquire only on success.
    #pragma unroll 1
    for (int left = 1 << 18; left; --left) {
        int base = __hip_atomic_load(&ws->base[expert], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (!__any(base == -1)) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            return u32(base);
        }
        __builtin_amdgcn_s_sleep(1);
    }
    progress_failure(ws);
    return Rows;
}

// Only after every local sender exited the offset polling and store loops.
__device__ __forceinline__ void reset_rank(RankReservation* ws, int lane) {
    for (int e = lane; e < MaxExperts; e += 64) {
        ws->counts[e].count = 0;
        ws->base[e] = -1;
    }
    if (!lane) ws->count_done = 0;
}
