#pragma once

// Included by dispatch_wave6.cuh inside namespace wave6.
// One token per wave for the C256 grids.
__device__ __forceinline__ void send(Input in, int rank, int ep, int lane, bool early = false, int tokens = -1) {
#ifdef DG_WAVE6_FUSED
    const int experts = in.epr;
#else
    const int experts = ep == 8 ? 48 : 24;
#endif
    const int wave = int(threadIdx.x) / 64;
    const int token = int(blockIdx.x) - 1 + wave * (int(gridDim.x) - 1);
    // This schedule has at most one row per wave for both supported grids.
#if DG_WAVE6_AGG
    __shared__ volatile u32 offsets[4][8];  // six adjacent LDS words per wave
    const bool active = token < (early ? tokens : (ep == 8 ? 192 : 96));
#else
    if (token >= (ep == 8 ? 192 : 96)) return;
    constexpr bool active = true;
#endif
    // Vary the order of the six bursts without changing the original slot.
    const int route = (token + rank + lane) % K;
    const int pair = token * K + route;
    // Peer table is immutable. A wave reads the table alongside route and scale.
    uintptr_t indexed = reinterpret_cast<uintptr_t>(in.peers[lane & (ep - 1)]);
    const uint2 sf = active ? in.scale_sum[token] : make_uint2(0,0);
    int expert = -1;
    u32 weight = 0;
    if (active && lane < K) {
        expert = in.ids[pair];
        weight = in.weights[pair];
    }
    // Force the four independent metadata reads ahead of slot reservation.
    asm volatile("" : "+v"(indexed), "+v"(weight) : "v"(sf.x), "v"(sf.y) : "memory");
    const bool valid = unsigned(expert) < unsigned(ep * experts);
    const u32 id = valid ? unsigned(expert) : 0u;
    const int dst = ep == 32 ? (experts == 14 ? id / 14u : id / 12u)
                             : (ep == 8 ? id / 48u : id / 24u);
    const int local = expert - dst * experts;
    const uintptr_t address = __shfl(static_cast<unsigned long long>(indexed), dst, 64);
    Peer* peer = reinterpret_cast<Peer*>(address);
    typedef u32 Vec __attribute__((ext_vector_type(4)));
    Vec part[5];

    // One returning vector atomic, masked to up to six independent updates.
    u32 slot = ~0u;
#if DG_WAVE6_AGG
    if (valid) slot = __hip_atomic_fetch_add(&in.ws->counts[expert].count, 1u,
                                              __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    if (valid) slot = __hip_atomic_fetch_add(peer->counter(local), 1u,
                                              __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    if (active) {
        auto src = in.data + token * H + lane * 16 + 2048;
        // Keep the 5 KiB row in 20 VGPRs per lane. Center the pointer so
        // signed immediate offsets cover the entire row without extra adds.
        asm volatile(
            "global_load_dwordx4 %0, %5, off offset:-2048 glc\n"
            "global_load_dwordx4 %1, %5, off offset:-1024 glc\n"
            "global_load_dwordx4 %2, %5, off glc\n"
            "global_load_dwordx4 %3, %5, off offset:1024 glc\n"
            "global_load_dwordx4 %4, %5, off offset:2048 glc\n"
            : "=&v"(part[0]), "=&v"(part[1]), "=&v"(part[2]), "=&v"(part[3]), "=&v"(part[4])
            : "v"(src) : "memory");
    }
#if DG_WAVE6_AGG
    // DTK lowers a volatile shared pointer to flat memory. Address LDS directly.
    u32 lds = u32(reinterpret_cast<uintptr_t>(&offsets[wave][lane & 7]));
    if (valid) asm volatile("ds_write_b32 %0, %1" :: "v"(lds), "v"(slot) : "memory");
    // Reuse the peer table already in registers. All lanes must take the shuffle.
    int cta = int(blockIdx.x) - 1;
    int dest = (DG_WAVE6_AGG == 1 ? cta : cta + wave * (int(gridDim.x) - 1)) & (ep - 1);
    uintptr_t target_peer = __shfl(static_cast<unsigned long long>(indexed), dest, 64);
    reserve_ranges(reinterpret_cast<Peer*>(target_peer), ep, in.ws, wave, lane, experts, early);
    if (!active) return;
    if (valid) {
        u32 base = get_base(in.ws, expert);
        asm volatile("ds_read_b32 %0, %1\n s_waitcnt lgkmcnt(0)"
                     : "=v"(slot) : "v"(lds) : "memory");
        slot += base;
    }
#endif
    // Compute the full address once per sending lane. Two readlane
    // instructions broadcast it to the full wave. Zero denotes a masked send.
    uintptr_t cursor = 0;
    if (slot < slot_rows(experts)) {
        const u32 row = local * slot_rows(experts) + slot;
        peer->meta(experts)[row] = make_uint4(sf.x, sf.y, weight,
                                              (rank << 22) | (token << 5) | route);
        cursor = reinterpret_cast<uintptr_t>(peer->data() + size_t(row) * H + 2048);
    }
    const u32 offset = lane * 16;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const uintptr_t target = u32(__builtin_amdgcn_readlane(u32(cursor), k)) |
              (uintptr_t(u32(__builtin_amdgcn_readlane(u32(cursor >> 32), k))) << 32);
        if (target) {
            asm volatile(
                "global_store_dwordx4 %0, %2, %1 offset:-2048 glc slc\n"
                "global_store_dwordx4 %0, %3, %1 offset:-1024 glc slc\n"
                "global_store_dwordx4 %0, %4, %1 glc slc\n"
                "global_store_dwordx4 %0, %5, %1 offset:1024 glc slc\n"
                "global_store_dwordx4 %0, %6, %1 offset:2048 glc slc\n"
                :: "v"(offset), "s"(target), "v"(part[0]), "v"(part[1]),
                   "v"(part[2]), "v"(part[3]), "v"(part[4]) : "memory");
            // EP16 benefits from limiting concurrent destination bursts.
            if (ep == 16) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
    }
    // Keep source vectors live until the final store has drained.
    drain();
    asm volatile("" :: "v"(part[0]), "v"(part[1]), "v"(part[2]),
                       "v"(part[3]), "v"(part[4]) : "memory");
#ifdef DG_WAVE6_FUSED
    // Base publication is after the reservation wave has read this count.
    // Reuse that local count as a countdown. Only the last drained writer
    // for this (source,expert) pair updates the remote high half.
    if (early && valid) {
        if (slot >= slot_rows(experts)) __builtin_trap();
        if (__hip_atomic_fetch_sub(&in.ws->counts[expert].count, 1u,
                __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == 1u)
            __hip_atomic_fetch_add(peer->counter(local), 1u << 16,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
#endif
    return;
}
