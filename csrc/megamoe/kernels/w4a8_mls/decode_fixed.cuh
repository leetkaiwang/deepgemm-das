// Persistent gfx938 decode, IPC or HIP fabric. The host checks full grid residency.
#pragma once
#include "mega_moe_decode_w4a8_mls.cuh"
#include "decode_gemm_k128.cuh"
#define DG_WAVE6_FUSED 1
#define DG_WAVE6_TUNED 1
#define DG_WAVE6_AGG 1
#include "dispatch_wave6.cuh"
#undef DG_WAVE6_AGG
#undef DG_WAVE6_TUNED
#undef DG_WAVE6_FUSED

namespace deep_gemm::mega::w4a8_mls {
namespace fixed {
using u32 = uint32_t;
constexpr int Grid = 216, H = wave6::H, IH = 2304;
constexpr int Shards = 4, Stride = 256 / sizeof(u32);
static_assert(Grid % Shards == 0);

inline bool supports(int ranks, int experts, int capacity, int topk, int hidden, int ih) {
    const bool layout = (experts == wave6::E && (ranks == 8 || ranks == 16 || ranks == 32)) ||
                        (experts == 448 && ranks == 32);
    return layout && topk == wave6::K && hidden == H && ih == IH &&
           (capacity == 64 || capacity == 128 || capacity == 192);
}

// First 32 pointers and the -1 sentinel range are initialized at allocation.
// A separate local allocation survives alternating original and opt replays.
struct alignas(256) Scratch {
    wave6::Peer* peers[32];
    wave6::RankReservation reserve;
    wave6::Plan plan;
    alignas(256) uint64_t ready[wave6::MaxTiles];  // epoch:48 | group:16
    alignas(256) u32 tail;
    alignas(256) u32 heads[2][Shards * Stride];
    alignas(256) u32 finished[wave6::MaxTiles][Stride];
};

__device__ __forceinline__ void await_count(u32* word, u32 goal) {
    if (!threadIdx.x) {
        while (__hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != goal)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1_vol\n s_dcache_inv\n s_waitcnt lgkmcnt(0)" ::: "memory");
}

struct Job {
    int expert, input, row, valid, n;
};

// The last N tile quantizes all valid rows of the group. No materialized
// dispatch compaction. The only compact activation buffer is the intermediate.
template<bool First, int M>
__device__ __forceinline__ void compute(const MlsFusedParams& p, wave6::Peer* inbox,
                                       uint8_t* const* peers_c, Job t, char* lds,
                                       int w, int lane, u32* head, u32& next) {
    constexpr int K = First ? H : IH;
    constexpr int Tiles = First ? 18 : 20;
    int bands[2] = {First ? w : 2*w, First ? w+4 : 2*w+1};
    int tile = t.expert * Tiles + t.n;
    const int8_t* a = First ? inbox->data() + t.input * H : p.loc->q_buf + t.row * IH;
    const int8_t* b = (First ? p.w13_ob_tmaj : p.w2_ob_tmaj) + int64_t(tile) * K * 128;
    auto scales = (First ? p.w13s_tmaj : p.w2s_ob) + tile * 256;
    int col = (lane >> 4) * 8;
    uint2 sf[M/16];
    f32x2_t bs[2][4];
    if constexpr (First) {
        #pragma unroll
        for (int j=0; j<2; ++j) {
            auto ptr = scales + bands[j]*32 + col;
            #pragma unroll
            for (int u=0; u<2; ++u) {
                float4 x = *reinterpret_cast<const float4*>(ptr + 4*u);
                bs[j][2*u] = {x.x,x.y};
                bs[j][2*u+1] = {x.z,x.w};
            }
        }
        __builtin_hcu_sched_barrier(0);
        #pragma unroll
        for (int m=0; m<M/16; ++m) {
            auto meta = inbox->meta(p.epr) + t.input + m*16 + (lane&15);
            sf[m] = *reinterpret_cast<const uint2*>(meta);
        }
        __builtin_hcu_sched_barrier(0);
    }

    vec4_int acc[M/16][4];
    kloop128<M,K,2>(a, b, t.valid, w, lane, bands, lds, acc);
    if constexpr (First) {
        #pragma unroll
        for (int m=0; m<M/16; ++m) asm volatile("" :: "v"(sf[m]) : "memory");
    }
    // One returning request per CTA, overlapped with the epilogue.
    if (!threadIdx.x)
        asm volatile("global_atomic_add %0, %1, %2, off glc"
                     : "=&v"(next) : "v"(head), "v"(1u) : "memory");
    if constexpr (First) {
        u32x4_t packed[M/16];
        uint16_t* addr[M/16];
        #pragma unroll
        for (int m=0; m<M/16; ++m) {
            float s = __uint_as_float(sf[m].x);
            int bias = int(sf[m].y << 3);
            // Use the original MLS reciprocal for both outputs, including
            // values at a BF16 rounding boundary before row quantization.
            #pragma unroll
            for (int r=0; r<4; ++r) {
                f32x2_t v[2];
                #pragma unroll
                for (int j=0; j<2; ++j) {
                    int raw = acc[m][j*2][r], low = acc[m][j*2+1][r];
                    v[j] = pk_mul_f32(pk_mul_f32(f32x2_t{float(raw-low),float(low-bias)},
                                                   f32x2_t{s,s}),bs[j][r]);
                }
                packed[m][r] = cvt_pk_bf16(
                    swiglu_hw_t<true>(v[0][0],v[1][0],p.clamp_val),
                    swiglu_hw_t<true>(v[0][1],v[1][1],p.clamp_val));
            }
            addr[m] = p.loc->bf16_buf + (t.row + m*16 + (lane&15))*IH + t.n*128 + w*32 + col;
        }
        __builtin_hcu_sched_barrier(0);
        #pragma unroll
        for (int m=0; m<M/16; ++m) {
            if (m<M/16-1 || m*16+(lane&15)<t.valid)
                asm volatile("global_store_dwordx4 %0, %1, off" ::
                             "v"(addr[m]),"v"(packed[m]) : "memory");
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        #pragma unroll
        for (int m=0; m<M/16; ++m)
            asm volatile("" :: "v"(addr[m]),"v"(packed[m]) : "memory");
    } else {
        // Transpose through the retired A banks to coalesce BF16 peer stores.
        decode_l2_epilogue_bf16_p2p_coalesced<M/16>(
            acc, p.loc->qs_sfrsum + t.row, scales, p.loc->l1_meta, peers_c, t.row,
            t.n, t.valid, threadIdx.x, lane, bands[0], bands[1], lds, H, 6);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
}

template<bool First>
__device__ __forceinline__ void serve(const MlsFusedParams& p, Scratch* s,
                                     uint8_t* const* peers_c, char* lds, uint64_t epoch) {
    constexpr int Tiles = First ? 18 : 20;
    const int tid = threadIdx.x, lane = tid & 63, w = __builtin_hcu_readfirstlane(tid >> 6);
    const u32 shard = blockIdx.x & (Shards-1);
    u32* head = s->heads[!First] + shard * Stride;
    u32 tasks = First ? 0 : ld_u32_smem(&s->plan.groups) * Tiles;
    auto inbox = s->peers[p.rank];
    u32 ticket = u32(reinterpret_cast<uintptr_t>(lds));
    u32 limit = 0;
    for (u32 i=blockIdx.x; ; ) {
        u32 pos = i / Tiles;
        u32 g = pos;
        if (First && pos >= (limit & ~wave6::Closed)) {
            // Re-read only when leaving the immutable prefix. All waves
            // agree on whether this claim is valid even across an append.
            do {
                limit = __hip_atomic_load(&s->plan.ready,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
                limit = __builtin_hcu_readfirstlane(limit);
                if (limit > pos) break;
                __builtin_amdgcn_s_sleep(1);
            } while (true);
            if (pos >= (limit & ~wave6::Closed)) break;
            asm volatile("buffer_wbinvl1_vol\n s_dcache_inv\n s_waitcnt lgkmcnt(0)" ::: "memory");
        } else if (!First && i >= tasks) break;
        if constexpr (!First) {
            // A ready slot covers all 20 columns of one quantized group.
            for (;;) {
                auto entry = __hip_atomic_load(s->ready+pos,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
                if ((entry >> 16) == epoch) {
                    g = __builtin_hcu_readfirstlane(u32(entry) & 0xffff);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            asm volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        u32 desc = ld_u32_smem(s->plan.work + g);
        u32 first = (desc & 0xffffu) >> 2, tail = desc & 3;
        u32 col = i - pos * Tiles;
        if constexpr (First) {
            // Transpose the 8 x 18 claims within a complete same-expert block.
            // Completion and quantization must use the physical group.
            const u32 tag = desc >> 16;
            if (tag) {
                const u32 sub = tag - 1, linear = sub * Tiles + col;
                const u32 m = linear % wave6::GroupWidth;
                col = linear / wave6::GroupWidth;
                g = g - sub + m;
                first = first - 4 * sub + 4 * m;
            }
        }
        auto tile = s->plan.dense + first;
        Job t{int(ld_u32_smem(&tile->expert))-p.rank*p.epr, int(ld_u32_smem(&tile->input_row)),
              int(first*16), int(tail*16 + ld_u32_smem(&tile[tail].valid)), int(col)};
        u32 next = 0;
        if (tail==0) compute<First,16>(p,inbox,peers_c,t,lds,w,lane,head,next);
        else if (tail==1) compute<First,32>(p,inbox,peers_c,t,lds,w,lane,head,next);
        else if (tail==2) compute<First,48>(p,inbox,peers_c,t,lds,w,lane,head,next);
        else compute<First,64>(p,inbox,peers_c,t,lds,w,lane,head,next);
        __syncthreads();
        // Borrow one LDS word between tiles. The low bit selects the quantizer.
        if (!tid) {
            u32 last = 0;
            if constexpr (First) {
                auto done = s->finished[g];
                last = __hip_atomic_fetch_add(done,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==Tiles-1;
                if (last) *done = 0;
            }
            u32 msg = ((Grid + next*Shards + shard) << 1) | last;
            asm volatile("ds_write_b32 %0, %1\n s_waitcnt lgkmcnt(0)" :: "v"(ticket),"v"(msg):"memory");
        }
        __syncthreads();
        u32 msg;
        asm volatile("ds_read_b32 %0, %1\n s_waitcnt lgkmcnt(0)" : "=v"(msg):"v"(ticket):"memory");
        msg = __builtin_hcu_readfirstlane(msg);
        __syncthreads();
        if constexpr (First) {
            if (msg & 1) {
                asm volatile("buffer_wbinvl1_vol" ::: "memory");
                if (tid < t.valid)
                    p.loc->l1_meta[t.row+tid] = inbox->meta(p.epr)[t.input+tid].w;
                decode_fullrow_bf16_to_i8_sfrsum<4>(p.loc->bf16_buf + t.row*IH,
                    p.loc->q_buf + t.row*IH, p.loc->qs_sfrsum + t.row, t.valid, w, lane, IH);
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
                __syncthreads();
                if (!tid) {
                    u32 slot = atomicAdd(&s->tail,1u);
                    __hip_atomic_store(s->ready+slot,(epoch << 16) | uint64_t(g),
                                       __ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
        i = msg >> 1;
    }
    if constexpr (First) {
        // A CTA may enter GEMM2 while other CTAs finish their GEMM1 claims.
        asm volatile("s_dcache_inv\n s_waitcnt lgkmcnt(0)" ::: "memory");
    } else {
        hf_fence_system();
        __syncthreads();
        auto done = &p.loc->hf_words[HF_L2_DONE];
        if (!tid) __hip_atomic_fetch_add(done,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
        await_count(done,Grid);
        if (!tid && blockIdx.x < Shards) {
            s->heads[0][shard*Stride] = 0;
            s->heads[1][shard*Stride] = 0;
        }
        if (!blockIdx.x && !tid) s->tail = 0;
        if (!blockIdx.x && tid<64) wave6::reset_rank(&s->reserve,tid);
    }
}

} // namespace fixed

__global__ __launch_bounds__(256,1)
void w4a8_mls_decode_4w_opt_fixed_kernel(const MlsFusedParams p, fixed::Scratch* s) {
    __shared__ __align__(256) char lds[16384];
    const int tid = threadIdx.x;
    auto loc = p.loc;
    asm volatile("s_dcache_inv\n s_waitcnt lgkmcnt(0)" ::: "memory");
    uint64_t epoch = ld_u64_smem(&loc->device_epoch);
    int slot = (epoch-1) & 1;
    auto src = loc->slot_my_u[slot];
    auto weights = reinterpret_cast<uint32_t*>(src + p.u_off.off_in_topk_w);
    wave6::Input in{&s->reserve, reinterpret_cast<int8_t*>(src + p.u_off.off_in_i8),
        reinterpret_cast<uint2*>(src + p.u_off.off_in_sfrsum),
        reinterpret_cast<int64_t*>(src + p.u_off.off_in_topk_idx), weights, s->peers, p.epr};
    wave6::stream_dispatch(in, &s->plan, p.rank, p.num_ranks, p.T);
    __syncthreads();
    fixed::serve<true>(p,s,nullptr,lds,epoch);
    fixed::serve<false>(p,s,loc->slot_peers_c[slot],lds,epoch);

    if (blockIdx.x == 0) {
        rank_barrier_wave0(loc->slot_peers_u[slot],p.rank,p.num_ranks,1);
        __syncthreads();
        if (!tid) __hip_atomic_store(&loc->hf_words[HF_COMB_READY],1u,
                                    __ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
    }
    fixed::await_count(&loc->hf_words[HF_COMB_READY],1);
    decode_phase5_bf16_topksum_wave(loc, loc->slot_my_c[slot],
            reinterpret_cast<const float*>(weights), p.out_y, p.T, fixed::H, 6,
            FastDivU32::unpack_u64(p.div_l2_pk), tid&63);
    hf_fence_system();
    __syncthreads();
    if (!tid && __hip_atomic_fetch_add(&loc->hf_words[HF_EXITED],1u,
                        __ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==fixed::Grid-1) {
        __hip_atomic_store(&s->plan.ready,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&loc->my_mb->retired_epoch,epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    }
}

} // namespace deep_gemm::mega::w4a8_mls
