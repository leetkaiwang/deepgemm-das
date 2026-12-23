// Standalone gfx938 W4A8 decode, same U1 offset-binary weight layout as MLS.
#pragma once
#include "mls_gemm_core.cuh"
namespace deep_gemm::mega::w4a8_mls {

// Load a 16x256 A panel in two directly transposed matrix loads per loader
// wave. Each half produces two adjacent K64 fragments in matrix-read order.
template<int M,int K,bool Wide=false>
__device__ __forceinline__ void prefetch_a256(const int8_t* a, int valid, int w, unsigned lds) {
    if((Wide && M==64) || (w<M/16 && w*16<valid)) {
        const auto addr=reinterpret_cast<uint64_t>(a+w*16*K);
        unsigned tail=unsigned(max(0,16*(w+1)-valid))<<8;
        #pragma unroll
        for(int half=0;half<2;++half) {
            uint64_t p=addr+half*128;
            rsrc_t ar={int(p),int((p>>32)&0xffff),K,int(tail)};
            unsigned dest=(lds+w*4096+half*2048)|0x80000000u;
            asm volatile("s_nop 0\n matrix_load_128x16_b8 %0, %1, moffset:0 t lds"
                         :: "s"(ar),"s"(dest) : "memory");
        }
    }
    return;
}

// Eight independent vector requests. The lane offset is a VGPR and the
// uniform offsets include the two bands of this wave for four K64 slices.
struct B256 { Reg16 data[4][2]; };
__device__ __forceinline__ void prefetch_b256(B256& b,rsrc_t br,int lane,int s0,int s1) {
    asm volatile(
        "buffer_load_dwordx4 %0, %8, %9, %10 offen\n"
        "buffer_load_dwordx4 %1, %8, %9, %11 offen\n"
        "buffer_load_dwordx4 %2, %8, %9, %12 offen\n"
        "buffer_load_dwordx4 %3, %8, %9, %13 offen\n"
        "buffer_load_dwordx4 %4, %8, %9, %14 offen\n"
        "buffer_load_dwordx4 %5, %8, %9, %15 offen\n"
        "buffer_load_dwordx4 %6, %8, %9, %16 offen\n"
        "buffer_load_dwordx4 %7, %8, %9, %17 offen\n"
        : "=&v"(b.data[0][0].d4),"=&v"(b.data[0][1].d4),
          "=&v"(b.data[1][0].d4),"=&v"(b.data[1][1].d4),
          "=&v"(b.data[2][0].d4),"=&v"(b.data[2][1].d4),
          "=&v"(b.data[3][0].d4),"=&v"(b.data[3][1].d4)
        : "v"(lane*16),"s"(br),"s"(s0),"s"(s1),"s"(s0+8192),"s"(s1+8192),
          "s"(s0+16384),"s"(s1+16384),"s"(s0+24576),"s"(s1+24576) : "memory");
    return;
}

// K64 panels are 8192 bytes apart. Keep four lane offsets invariant
// across all K256 steps and advance only two scalar band bases.
__device__ __forceinline__ void prefetch_b_wide(B256& b,rsrc_t br,int lane,int s0,int s1) {
    asm volatile(
        "buffer_load_dwordx4 %0, %8, %12, %13 offen\n"
        "buffer_load_dwordx4 %1, %8, %12, %14 offen\n"
        "buffer_load_dwordx4 %2, %9, %12, %13 offen\n"
        "buffer_load_dwordx4 %3, %9, %12, %14 offen\n"
        "buffer_load_dwordx4 %4, %10, %12, %13 offen\n"
        "buffer_load_dwordx4 %5, %10, %12, %14 offen\n"
        "buffer_load_dwordx4 %6, %11, %12, %13 offen\n"
        "buffer_load_dwordx4 %7, %11, %12, %14 offen\n"
        : "=&v"(b.data[0][0].d4),"=&v"(b.data[0][1].d4),
          "=&v"(b.data[1][0].d4),"=&v"(b.data[1][1].d4),
          "=&v"(b.data[2][0].d4),"=&v"(b.data[2][1].d4),
          "=&v"(b.data[3][0].d4),"=&v"(b.data[3][1].d4)
        : "v"(lane*16),"v"(lane*16+8192),"v"(lane*16+16384),"v"(lane*16+24576),
          "s"(br),"s"(s0),"s"(s1) : "memory");
    return;
}

template<int M,bool Wide=false,int Panels=4,typename BBank=B256>
__device__ __forceinline__ void consume256(unsigned src,const BBank& b,vec4_int (&acc)[M/16][4]) {
    constexpr int R=M/16;
    set_m0_lds(src);
    unsigned mask;
    asm("s_mov_b32 %0, 0x0f0f0f0f":"=s"(mask));
    // Issue all four LDS panels up front. M64 gives 16 reads into 64
    // VGPRs. The first wait covers two reads to avoid the all-ones
    // lgkmcnt field, which the decoder prints as an unconstrained wait.
    Reg16 frag[Panels][R];
    static_for<Panels>([&](auto sub) {
        constexpr int i=decltype(sub)::value;
        static_for<R>([&](auto row) {
            constexpr int m=decltype(row)::value;
            ds_read_a_1<(m*Panels+i)*1024>(frag[i][m]);
        });
    });
    static_for<Panels>([&](auto sub) {
        constexpr int i=decltype(sub)::value;
        auto& a=frag[i];
        Reg16 low[2];
        // P=16*even+(odd+8). Keep P signed and extract odd+8 in parallel.
        #pragma unroll
        for(int j=0;j<2;++j)
            #pragma unroll
            for(int t=0;t<4;++t)
                asm("v_and_b32 %0, %1, %2":"=v"(low[j].d4[t]):"s"(mask),"v"(b.data[i][j].d4[t]));
        static_for<R>([&](auto row) {
            constexpr int m=decltype(row)::value;
            constexpr int pending=(Panels-i)*R-m-1;
            if constexpr(Wide) {
                if constexpr(m==0)
                    asm volatile("s_waitcnt lgkmcnt(%0)"::"n"((Panels-1-i)*R):"memory");
            } else if constexpr(!(M==64 && pending==14))
                asm volatile("s_waitcnt lgkmcnt(%0)"::"n"(pending==15?14:pending):"memory");
            __builtin_hcu_sched_barrier(0);
            #pragma unroll
            for(int k=0;k<2;++k)
                #pragma unroll
                for(int j=0;j<2;++j) {
                    acc[m][j*2]=__builtin_hcu_mmac_i32_16x16x32_i8(
                        a[m].i8[k],b.data[i][j].i8[k],acc[m][j*2]);
                    acc[m][j*2+1]=__builtin_hcu_mmac_i32_16x16x32_i8(
                        a[m].i8[k],low[j].i8[k],acc[m][j*2+1]);
                }
        });
    });
    return;
}

template<int M,int K,bool Wide=false>
__device__ __forceinline__ void kloop256(const int8_t* a,const int8_t* b,int valid,
        int w,int lane,const int (&bands)[2],char* lds,vec4_int (&acc)[M/16][4]) {
    static_assert(K%256==0 && (M==16 || M==32 || M==48 || M==64));
    constexpr int N=K/256;
    const unsigned base=__builtin_hcu_readfirstlane(unsigned(reinterpret_cast<uintptr_t>(lds)));
    const int off0=__builtin_hcu_readfirstlane(bands[0]*1024);
    const int off1=__builtin_hcu_readfirstlane(bands[1]*1024);
    const rsrc_t br=make_b_rsrc(uniform_ptr(b));
    a=uniform_ptr(a);
    B256 banks[2];
    auto load=[&](B256& dst,rsrc_t desc,int l,int lo,int hi) {
        if constexpr(Wide) prefetch_b_wide(dst,desc,l,lo,hi);
        else prefetch_b256(dst,desc,l,lo,hi);
    };
    prefetch_a256<M,K,Wide>(a,valid,w,base);
    load(banks[0],br,lane,off0,off1);
    #pragma unroll
    for(int m=0;m<M/16;++m)
        #pragma unroll
        for(int j=0;j<4;++j) acc[m][j]={0,0,0,0};
    // Fixed alternating register banks avoid copying an outstanding load
    // into the next iteration's operands. Odd K256 count leaves one last step.
    #pragma unroll 1
    for(int pair=0;pair<N;pair+=2) {
        static_for<2>([&](auto slot) {
            constexpr int i=decltype(slot)::value;
            const int s=pair+i;
            if(s<N) {
                auto& cur=banks[i];
                asm volatile("s_waitcnt vmcnt(0)\n s_barrier"
                    : "+v"(cur.data[0][0].d4),"+v"(cur.data[0][1].d4),
                      "+v"(cur.data[1][0].d4),"+v"(cur.data[1][1].d4),
                      "+v"(cur.data[2][0].d4),"+v"(cur.data[2][1].d4),
                      "+v"(cur.data[3][0].d4),"+v"(cur.data[3][1].d4) :: "memory");
                if(s+1<N) {
                    prefetch_a256<M,K,Wide>(a+(s+1)*256,valid,w,base+(1-i)*M*256);
                    load(banks[1-i],br,lane,off0+(s+1)*32768,off1+(s+1)*32768);
                }
                __builtin_hcu_sched_barrier(0);
                consume256<M,Wide>(base+i*M*256,cur,acc);
                __builtin_hcu_sched_barrier(0);
            }
        });
    }
    return;
}
} // namespace
