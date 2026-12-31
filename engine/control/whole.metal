#include <metal_stdlib>
using namespace metal;

// Match the scalar order of the NEON kernel: 32 indexed FMA chains, then
// 16/8/4 and adjacent pairs, then the final two sums.
inline float finish(float v) {
    v += simd_shuffle_xor(v, ushort(16));
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    return v;
}

// Skip exception comparisons inside the contiguous runs between patched tiles.
inline uint make_bits(device const uchar *body, uint i, uint n, uint base) {
    uint f=body[i], e=base+((body[n+(i>>1)]>>((i&1)*4))&15u);
    return ((f&128u)<<24)|(e<<23)|((f&127u)<<16);
}
kernel void runs(device const uchar *body [[buffer(0)]],
                 device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                 constant uint* shape [[buffer(3)]], device const uint *idx [[buffer(4)]],
                 uint tid [[thread_position_in_grid]]) {
    uint r=tid>>5, lane=tid&31, width=shape[1];
    if(r>=shape[0])return;
    body+=shape[4];
    uint p=idx[r], end=idx[r+1], j=0;
    uint pair=p<end ? idx[p++] : 0xffffffffu;
    float s=0;
    while(j<width){
        uint limit=min(width,pair&65504u);
        #pragma clang loop unroll_count(4)
        for(;j<limit;j+=32){
            uint col=j+lane;
            uint bits=make_bits(body,r*width+col,shape[3],shape[2]);
            s=fma(as_type<float>(bits),x[col],s);
        }
        if(j==width)break;
        uint col=j+lane;
        uint bits=make_bits(body,r*width+col,shape[3],shape[2]);
        do{
            if(col==(pair&65535u))bits=(bits&0x807fffffu)|((pair>>16)<<23);
            pair=p<end ? idx[p++] : 0xffffffffu;
        }while((pair&65535u)<j+32);
        s=fma(as_type<float>(bits),x[col],s);
        j+=32;
    }
    s=finish(s);
    if(!lane)y[r]=s;
}

kernel void raw4(device const ushort *w [[buffer(0)]],
                device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                constant uint* shape [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    uint r=tid>>5, lane=tid&31, width=shape[1];
    if(r>=shape[0])return;
    float s=0;
    #pragma clang loop unroll_count(4)
    for(uint col=lane;col<width;col+=32){
        float v=as_type<float>(uint(w[(shape[4]>>1)+r*width+col])<<16);
        s=fma(v,x[col],s);
    }
    s=finish(s);
    if(!lane)y[r]=s;
}


#include <metal_stdlib>
using namespace metal;

// Qwen2.5 3B. Requires 32-lane SIMD groups; fixed reduction order.
inline float aux_sum32(float x) {
    x += simd_shuffle_xor(x,ushort(16));
    x += simd_shuffle_xor(x,ushort(8));
    x += simd_shuffle_xor(x,ushort(4));
    x += simd_shuffle_xor(x,ushort(2));
    x += simd_shuffle_xor(x,ushort(1));
    return x;
}

// One group of 256 threads. Input and output states are separate.
kernel void rms(device const float *state [[buffer(0)]],
                device float *buf [[buffer(1)]],
                device const float *w [[buffer(2)]],
                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    float sum=0.0f;
    for(uint j=tid;j<2048;j+=256)sum=fma(state[j],state[j],sum);
    sum=aux_sum32(sum);
    if((tid&31)==0)part[tid>>5]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq=((part[0]+part[1])+(part[2]+part[3]))+
             ((part[4]+part[5])+(part[6]+part[7]));
    float scale=1.0f/sqrt(sq*(1.0f/2048.0f)+1.0e-6f);
    for(uint j=tid;j<2048;j+=256)buf[j]=(state[j]*scale)*w[j];
}

kernel void skip(device float *state [[buffer(0)]],
                 device const float *buf [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    if(i<2048)state[i]+=buf[i];
}

kernel void applygate(device float *gate [[buffer(0)]],
                      device const float *up [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if(i<11008){
        float g=gate[i];
        gate[i]=(g/(1.0f+exp(-g)))*up[i];
    }
}

// One thread per RoPE pair, within a 128-element head.
kernel void prep(device float *q [[buffer(0)]],
                 device float *kt [[buffer(1)]],
                 device float *vt [[buffer(2)]],
                 device const float *qbias [[buffer(3)]],
                 device const float *kbias [[buffer(4)]],
                 device const float *vbias [[buffer(5)]],
                 device const float *cosine [[buffer(6)]],
                 device const float *sine [[buffer(7)]],
                 uint i [[thread_position_in_grid]]) {
    if(i>=1024)return;
    uint j=i&63, a=(i>>6)*128+j, b=a+64;
    float c=cosine[j], s=sine[j];
    float u=q[a]+qbias[a], v=q[b]+qbias[b];
    q[a]=u*c-v*s;
    q[b]=v*c+u*s;
    if(i<128){
        u=kt[a]+kbias[a];
        v=kt[b]+kbias[b];
        kt[a]=u*c-v*s;
        kt[b]=v*c+u*s;
    }
    if(i<256)vt[i]+=vbias[i];
}

// Exactly 16 groups of 128 threads. One group per query head.
// Cached K,V start at the current layer. Layout [time][2][128].
// Four SIMD groups score four consecutive cache positions in parallel.
kernel void attn(device const float *q [[buffer(0)]],
                 device const float *keys [[buffer(1)]],
                 device const float *values [[buffer(2)]],
                 device float *out [[buffer(3)]],
                 constant uint& pos [[buffer(4)]],
                 uint head [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scores[512];
    uint lane=tid&31, group=tid>>5;
    uint qo=head*128, kv=(head>>3)*128;
    float q0=q[qo+lane],q1=q[qo+lane+32],q2=q[qo+lane+64],q3=q[qo+lane+96];
    for(uint t=group;t<=pos;t+=4){
        uint i=t*256+kv+lane;
        float dp=q0*keys[i];
        dp=fma(q1,keys[i+32],dp);
        dp=fma(q2,keys[i+64],dp);
        dp=fma(q3,keys[i+96],dp);
        dp=aux_sum32(dp);
        if(lane==0)scores[t]=dp*(1.0f/sqrt(128.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(group==0){
        float peak=-INFINITY;
        for(uint t=lane;t<=pos;t+=32)peak=max(peak,scores[t]);
        peak=max(peak,simd_shuffle_xor(peak,ushort(16)));
        peak=max(peak,simd_shuffle_xor(peak,ushort(8)));
        peak=max(peak,simd_shuffle_xor(peak,ushort(4)));
        peak=max(peak,simd_shuffle_xor(peak,ushort(2)));
        peak=max(peak,simd_shuffle_xor(peak,ushort(1)));
        float sum=0.0f;
        for(uint t=lane;t<=pos;t+=32){
            float v=exp(scores[t]-peak);
            scores[t]=v;
            sum+=v;
        }
        sum=aux_sum32(sum);
        for(uint t=lane;t<=pos;t+=32)scores[t]/=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z=0.0f;
    for(uint t=0;t<=pos;++t)z=fma(scores[t],values[t*256+kv+tid],z);
    out[qo+tid]=z;
}
