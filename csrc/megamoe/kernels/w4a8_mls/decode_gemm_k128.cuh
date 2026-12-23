#pragma once
#include "decode_gemm_k256.cuh"

namespace deep_gemm::mega::w4a8_mls {
struct B128 { Reg16 data[2][2]; };

template<int M,int K>
__device__ __forceinline__ void prefetch_a128(const int8_t* a,int valid,int w,unsigned dst) {
    // Each participating wave owns one 16x128 panel. Work descriptors
    // guarantee 16*(M/16-1) < valid <= M, even for a short final group.
    if(M==64 || w<M/16) {
        auto addr=reinterpret_cast<uint64_t>(a+w*16*K);
        int tail=max(0,16*(w+1)-valid)<<8;
        rsrc_t ar={int(addr),int((addr>>32)&0xffff),K,tail};
        unsigned dest=(dst+w*2048)|0x80000000u;
        asm volatile("s_nop 0\n matrix_load_128x16_b8 %0, %1, moffset:0 t lds"
                     :: "s"(ar),"s"(dest) : "memory");
    }
    return;
}

__device__ __forceinline__ void prefetch_b128(B128& b,rsrc_t br,int lane,int lo,int hi) {
    asm volatile(
        "buffer_load_dwordx4 %0, %4, %6, %7 offen\n"
        "buffer_load_dwordx4 %1, %4, %6, %8 offen\n"
        "buffer_load_dwordx4 %2, %5, %6, %7 offen\n"
        "buffer_load_dwordx4 %3, %5, %6, %8 offen"
        : "=&v"(b.data[0][0].d4),"=&v"(b.data[0][1].d4),
          "=&v"(b.data[1][0].d4),"=&v"(b.data[1][1].d4)
        : "v"(lane*16),"v"(lane*16+8192),"s"(br),"s"(lo),"s"(hi) : "memory");
    return;
}

// Ahead=1 holds two K128 payloads per wave. Ahead=2 rotates four
// physical banks to keep two future K128 requests in flight without
// copying pending VGPRs. A uses exactly two K128 LDS slots in both.
template<int M,int K,int Ahead>
__device__ __forceinline__ void kloop128(const int8_t* a,const int8_t* b,int valid,
        int w,int lane,const int (&bands)[2],char* lds,vec4_int (&acc)[M/16][4]) {
    static_assert(K%256==0 && (M==16 || M==32 || M==48 || M==64));
    constexpr int steps=K/128;
    unsigned base=__builtin_hcu_readfirstlane(unsigned(reinterpret_cast<uintptr_t>(lds)));
    int lo=__builtin_hcu_readfirstlane(bands[0]*1024);
    int hi=__builtin_hcu_readfirstlane(bands[1]*1024);
    rsrc_t br=make_b_rsrc(uniform_ptr(b));
    a=uniform_ptr(a);
    static_assert(Ahead==1 || Ahead==2);
    constexpr int banks=2*Ahead;
    B128 bank[banks];
    prefetch_a128<M,K>(a,valid,w,base);
    prefetch_b128(bank[0],br,lane,lo,hi);
    if constexpr(Ahead==2) prefetch_b128(bank[1],br,lane,lo+16384,hi+16384);
    #pragma unroll
    for(int m=0;m<M/16;++m)
        #pragma unroll
        for(int j=0;j<4;++j) acc[m][j]={0,0,0,0};
    #pragma unroll 1
    for(int block=0;block<steps;block+=banks) {
        static_for<banks>([&](auto slot) {
            constexpr int i=decltype(slot)::value;
            constexpr int ping=i%2;
            int stage=block+i;
            if(stage<steps) {
                auto& cur=bank[i];
                // At steady state only the four younger B requests may
                // remain pending. Drain before the last (unprefetched) step.
                if constexpr(Ahead==2) {
                    if(stage+1==steps) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
                // Bind the bank to a single wait across loop and tail paths.
                asm volatile("s_waitcnt vmcnt(%4)\n s_barrier"
                    : "+v"(cur.data[0][0].d4),"+v"(cur.data[0][1].d4),
                      "+v"(cur.data[1][0].d4),"+v"(cur.data[1][1].d4)
                    : "n"(4*(Ahead-1)) : "memory");
                if(stage+1<steps)
                    prefetch_a128<M,K>(a+(stage+1)*128,valid,w,base+(1-ping)*M*128);
                if(stage+Ahead<steps) {
                    int off=(stage+Ahead)*16384;
                    prefetch_b128(bank[(i+Ahead)%banks],br,lane,lo+off,hi+off);
                }
                __builtin_hcu_sched_barrier(0);
                consume256<M,true,2>(base+ping*M*128,cur,acc);
                __builtin_hcu_sched_barrier(0);
            }
        });
    }
    return;
}
}
