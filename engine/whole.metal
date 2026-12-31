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

#define AUDIT 0

// Per-position byte = sign and seven-bit label. All remaining information is in the suffix stream.
// All four lengths in a lane are available at once, independently of other corrections.
kernel void direct8(device const uint* base [[buffer(0)]],device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                 constant uint4& cfg [[buffer(3)]],
#if AUDIT
                 device ushort *trace [[buffer(5)]], device uint *checks [[buffer(6)]],
#endif
                 uint tid [[thread_position_in_grid]]) {
    uint r=tid>>5,lane=tid&31,h=cfg.x,d=cfg.y;
    base+=cfg.w;
    device const uint *book=base+8;
    device const ushort *col=(device const ushort *)(book+128);
    device const uint2 *meta=(device const uint2 *)(book+128+d/2);
    device const uint *payload=(device const uint *)(meta+h);
    uint2 cur=meta[r];
    device const uint *low=payload+r*d/4;
    device const uint *tail=payload+h*(d/4)+cur.y;
    uint pos=0;
    float sum=0;
    for(uint tile=0;tile<d;tile+=256){
        uint v[2],tag[8],length[2];
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint j=tile/4+lane+32*g;
            v[g]=low[j];
            uint len=0;
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint cell=book[(v[g]>>(8*k))&127];
                len+=cell>>16;
                tag[4*g+k]=cell;
            }
            length[g]=len;
        }
        uint counts=length[0]+(length[1]<<16);
        uint pref=simd_prefix_exclusive_sum(counts);
        uint both=simd_broadcast(pref+counts,ushort(31));
        uint start=pos;
        pos+=(both&65535u)+(both>>16);
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint which=start+(g==0?(pref&65535u):(both&65535u)+(pref>>16));
            uint a=tag[4*g]>>16,b=tag[4*g+1]>>16,c=tag[4*g+2]>>16;
            uint mid=which+a+b, loc=mid>>5,rshift=mid&31;
            // Each pair fits in 30 bits. prev[31] is the bit before mid.
            // If mid=0 the previous word is in the tag block, which is always present.
            uint bottom=payload[h*(d/4)+cur.y+loc-1];
            uint prev=uint((ulong(bottom)|(ulong(tail[loc])<<32))>>rshift);
            uint next=uint((ulong(tail[loc])|(ulong(tail[loc+1])<<32))>>rshift);
            uint seq[4]={prev>>((32-a-b)&31),prev>>((32-b)&31),next,next>>c};
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint j=tile+lane+128*g+32*k;
                uint cell=tag[4*g+k],window=seq[k];
                uint value=cell+(window&((1u<<(cell>>16))-1u))+cur.x+col[j];
                uint sign=((v[g]>>(8*k))&128u)<<24;
                uint fb=((value&32767u)<<16)|sign;
#if AUDIT
                trace[r*d+j]=ushort(fb>>16);
#endif
                sum=fma(as_type<float>(fb),x[j],sum);
            }
        }
    }
    sum=finish(sum);
    if(!lane){
        y[r]=sum;
#if AUDIT
        uint wanted=r+1==h?base[5]:meta[r+1].y;
        checks[r]=uint(cur.y+((pos+31)>>5)!=wanted);
#endif
    }
}

// Read a PAIRX064 packet directly. Word addresses are packet-relative.
// Width multiple of 256 for these matrices, 128 rows per chunk except last.
kernel void paired(device const uint* packet [[buffer(0)]],device const float *x [[buffer(1)]],device float *y [[buffer(2)]],
                 constant uint4& cfg [[buffer(3)]],
#if AUDIT
                 device ushort *trace [[buffer(5)]], device uint *checks [[buffer(6)]],
#endif
                 uint tid [[thread_position_in_grid]]) {
    uint r=tid>>5, lane=tid&31,h=cfg.x,d=cfg.y;
    packet+=cfg.w;
    device const uint2 *book=(device const uint2 *)(packet+cfg.z-128);
    device const ushort *col=(device const ushort *)(packet+68);
    device const uint *rows=packet+68+d/2;
    device const uint *fixed=rows+2*h;
    uint start=r&~127u;
    device const uint *chunk=fixed+start*(d*5/16);
    device const uint *low=chunk+(r-start)*(d/4);
    device const uchar *high=(device const uchar *)(chunk+min(h-start,128u)*(d/4))+(r-start)*(d/4);
    uint anchor=rows[r*2]*65537u,rowoffset=rows[r*2+1];
    device const uint *tail=fixed+h*(d*5/16)+rowoffset;
    uint pos=0;
    float s=0;
    for(uint tile=0;tile<d;tile+=256){
        uint v[2],length[2]; uint2 t[4];
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint ix=tile/4+lane+32*g;
            v[g]=low[ix];
            uint tags=(v[g]>>28)|(uint(high[ix])<<4);
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                uint p=g*2+j;
                t[p]=book[(tags>>(6*j))&63];
            }
            length[g]=(t[2*g].x>>27)+(t[2*g+1].x>>27);
        }
        uint counts=length[0]+(length[1]<<16);
        uint pref=simd_prefix_exclusive_sum(counts);
        uint total=simd_broadcast(pref+counts,ushort(31));
        uint origin=pos;
        pos+=(total&65535u)+(total>>16);
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint jj=tile+128*g+lane;
            uint2 centers=(uint2(col[jj],col[jj+64])&511u)+((uint2(col[jj+32],col[jj+96])&511u)<<16)+anchor;
            uint begin=origin+(g==0?(pref&65535u):(total&65535u)+(pref>>16));
            uint a=begin>>5,bshift=begin&31u;
            uint window=uint((ulong(tail[a])|(ulong(tail[a+1])<<32))>>bshift);
            uint split=t[2*g].x>>27;
            uint second=window>>split;
            // Span over 32 bits is possible only for two adjacent escapes.
            // Avoid a third word read on all ordinary SIMD groups.
            if(length[g]>32u){
                uint b2=begin+split;
                uint ix=b2>>5;
                second=uint((ulong(tail[ix])|(ulong(tail[ix+1])<<32))>>(b2&31u));
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                uint p=g*2+j;
                uint raw=j==0?window:second;
                // Both 9-bit fields and their corrections fit separately in 16 bits.
                uint lo=raw&(t[p].y&511u);
                uint hi=(raw<<((t[p].x>>9)&31u))&(t[p].y&0xffff0000u);
                uint both=t[p].x+centers[j]+lo+hi;
                #pragma clang loop unroll(full)
                for(uint b=0;b<2;b++){
                    uint idx=tile+lane+p*64+b*32;
                    uint top=both>>(16*b);
                    uint base=v[g]>>(14*j+7*b);
                    uint fb=((top&511u)<<22)|((base&63u)<<16)|((base&64u)<<25);
#if AUDIT
                    trace[r*d+idx]=ushort(fb>>16);
#endif
                    s=fma(as_type<float>(fb),x[idx],s);
                }
            }
        }
    }
    s=finish(s);
    if(!lane){
        y[r]=s;
#if AUDIT
        uint wanted=r+1==h?cfg.z-(68+d/2+2*h+h*(d*5/16))-2:rows[r*2+3];
        checks[r]=uint(rowoffset+((pos+31)>>5)!=wanted);
#endif
    }
}


#include <metal_simdgroup_matrix>
// The M4 register pattern is verified in mapping.mm and all 45M BF16 words
// are checked with the original input. The code targets this hardware only.
kernel void lowrank(device const uint* base [[buffer(0)]],device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                 constant uint4& cfg [[buffer(3)]],
#if AUDIT
                 device ushort *trace [[buffer(5)]], device uint *checks [[buffer(6)]],
                 device uint *integerTrace [[buffer(7)]],
#endif
                 uint tid [[thread_position_in_grid]]) {
    base+=cfg.w;
    uint warp=tid>>5,lane=tid&31,h=cfg.x,d=cfg.y,n=base[4],m=(n+7u)&~7u;
    device const ushort *map=(device const ushort *)(base+16+256);
    if(warp<m/8){
        uint row0=warp*8,r=row0+((lane>>1)&3)+(lane>>4)*4, outRow=map[min(r,n-1u)];
        uint c0=(lane&1)*2+((lane>>3)&1)*4;
        device const half *basis=(device const half *)(map+h);
        device const uint *rows=(device const uint *)(basis+64*d);
        device const uint *info=rows+24*m;
        device const uint *addresses=info+m;
        device const uint *labels=addresses+m/8;
        device const uint *codes=labels+warp*d;
        uint param=info[r],sd=param&65535u;
        uint address=addresses[warp];
        device const uint *tail=labels+(m/8)*d+address;
        float unit=as_type<float>(uint(127+(int(param<<8)>>24))<<23);
        float2 s[4]={0,0,0,0};
        uint pos=0;
        simdgroup_half8x8 a[8];
        uint fields[6];
        #pragma clang loop unroll(full)
        for(uint k=0;k<6;k++)fields[k]=rows[warp*192+32*k+lane];
        #pragma clang loop unroll(full)
        for(uint i=0;i<8;i++){
            // Each pair starts in word floor(24*i/32). Crossings occur only at shifts 16 and 24.
            uint j=(24*i)>>5,q=(24*i)&31;
            uint pair=fields[j]>>q;
            if(q>8)pair|=fields[j+1]<<(32-q);
            a[i].thread_elements()[0]=half(int(pair<<20)>>20);
            a[i].thread_elements()[1]=half(int(pair<<8)>>20);
        }
        bool slow=warp<base[5];
        for(uint start=0;start<d;start+=32){
            uint tag=codes[start+lane];
            float2 dots[4];
            simdgroup_float8x8 acc[4];
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++)acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
            if(!slow){
                #pragma clang loop unroll(full)
                for(uint k=0;k<8;k++){
                    simdgroup_half8x8 b;
                    #pragma clang loop unroll(full)
                    for(uint j=0;j<4;j++){
                        simdgroup_load(b,basis+8*k*d+start+8*j,d);
                        simdgroup_multiply_accumulate(acc[j],a[k],b,acc[j]);
                    }
                }
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)dots[j]=float2(acc[j].thread_elements()[0],acc[j].thread_elements()[1]);
            }else{
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++){
                    int2 v=int2(0);
                    #pragma clang loop unroll(full)
                    for(uint k=0;k<8;k+=2){
                        simdgroup_half8x8 b;
                        simdgroup_float8x8 p=make_filled_simdgroup_matrix<float,8,8>(0.f);
                        simdgroup_load(b,basis+8*k*d+start+8*j,d);
                        simdgroup_multiply_accumulate(p,a[k],b,p);
                        simdgroup_load(b,basis+8*(k+1)*d+start+8*j,d);
                        simdgroup_multiply_accumulate(p,a[k+1],b,p);
                        v+=int2(p.thread_elements()[0],p.thread_elements()[1]);
                    }
                    dots[j]=float2(v);
                }
            }
            uint2 item[4],pred[4],length[4];
            uint lens[4];
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                uint2 f=as_type<uint2>(dots[j]*unit);
                uint2 z=(f+32767u+((f>>16)&1u))>>16;
                pred[j]=z;
                uint2 mag=z&32767u;
                uint2 g=uint2(clamp(((int2(mag)-int(sd))>>6)+5,0,15));
                uint id=tag>>(8*j);
                item[j]=uint2(base[16+g.x*16+(id&15)],base[16+g.y*16+((id>>4)&15)]);
                length[j]=item[j]>>16;
                lens[j]=length[j].x+length[j].y;
            }
            uint2 counts=uint2(lens[0]+(lens[1]<<16),lens[2]+(lens[3]<<16));
            uint2 pref=uint2(simd_prefix_exclusive_sum(counts.x),simd_prefix_exclusive_sum(counts.y));
            uint2 both=simd_broadcast(pref+counts,ushort(31));
            uint loc[4]={pos+(pref.x&65535),pos+(both.x&65535)+(pref.x>>16),0,0};
            pos+=(both.x&65535)+(both.x>>16);
            loc[2]=pos+(pref.y&65535);loc[3]=pos+(both.y&65535)+(pref.y>>16);
            pos+=(both.y&65535)+(both.y>>16);
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                uint col=start+8*j+c0;
                uint word=min(loc[j]>>5,base[7]-address);
                uint seq=uint((ulong(tail[word])|(ulong(tail[word+1])<<32))>>(loc[j]&31));
                uint2 extra=uint2(seq,seq>>length[j].x)&((uint2(1u)<<length[j])-1u);
                uint2 exact=((item[j]+extra+max(pred[j]&32767u,sd))^(pred[j]&32768u))&65535u;
#if AUDIT
                if(r<n){
                    integerTrace[r*d+col]=pred[j].x;integerTrace[r*d+col+1]=pred[j].y;
                    trace[outRow*d+col]=ushort(exact.x);trace[outRow*d+col+1]=ushort(exact.y);
                }
#endif
                float2 xv=float2(x[col],x[col+1]);
                s[j]=fma(as_type<float2>(exact<<16),xv,s[j]);
            }
        }
        // Exactly the same final reductions as the CPU and G12 lanes.
        float2 v=(s[0]+s[2])+(s[1]+s[3]);
        v+=simd_shuffle_xor(v,ushort(8));
        float dot=v.x+v.y;
        dot+=simd_shuffle_xor(dot,ushort(1));
        if((lane&9)==0 && r<n){
            y[outRow]=dot;
#if AUDIT
            uint wanted=warp+1==m/8?base[7]:addresses[warp+1];
            checks[outRow]=uint(address+((pos+31)>>5)!=wanted);
#endif
        }
        return;
    }
    uint r=warp-m/8;
    h-=n;
    if(r>=h)return;
    uint outRow=map[n+r];
    base+=base[6];
    device const uint *book=base+8;
    device const ushort *col=(device const ushort *)(book+128);
    device const uint2 *meta=(device const uint2 *)(book+128+d/2);
    device const uint *payload=(device const uint *)(meta+h);
    uint2 cur=meta[r];
    device const uint *low=payload+r*d/4;
    device const uint *tail=payload+h*(d/4)+cur.y;
    uint pos=0;
    float sum=0;
    for(uint tile=0;tile<d;tile+=256){
        uint v[2],tag[8],length[2];
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint j=tile/4+lane+32*g;
            v[g]=low[j];
            uint len=0;
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint cell=book[(v[g]>>(8*k))&127];
                len+=cell>>16;
                tag[4*g+k]=cell;
            }
            length[g]=len;
        }
        uint counts=length[0]+(length[1]<<16);
        uint pref=simd_prefix_exclusive_sum(counts);
        uint both=simd_broadcast(pref+counts,ushort(31));
        uint start=pos;
        pos+=(both&65535u)+(both>>16);
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint which=start+(g==0?(pref&65535u):(both&65535u)+(pref>>16));
            uint a=tag[4*g]>>16,b=tag[4*g+1]>>16,c=tag[4*g+2]>>16;
            uint mid=which+a+b, loc=mid>>5,rshift=mid&31;
            // Each pair fits in 30 bits. prev[31] is the bit before mid.
            // If mid=0 the previous word is in the tag block, which is always present.
            uint bottom=payload[h*(d/4)+cur.y+loc-1];
            uint prev=uint((ulong(bottom)|(ulong(tail[loc])<<32))>>rshift);
            uint next=uint((ulong(tail[loc])|(ulong(tail[loc+1])<<32))>>rshift);
            uint seq[4]={prev>>((32-a-b)&31),prev>>((32-b)&31),next,next>>c};
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint j=tile+lane+128*g+32*k;
                uint cell=tag[4*g+k],window=seq[k];
                uint value=cell+(window&((1u<<(cell>>16))-1u))+cur.x+col[j];
                uint sign=((v[g]>>(8*k))&128u)<<24;
                uint fb=((value&32767u)<<16)|sign;
#if AUDIT
                trace[outRow*d+j]=ushort(fb>>16);
#endif
                sum=fma(as_type<float>(fb),x[j],sum);
            }
        }
    }
    sum=finish(sum);
    if(!lane){
        y[outRow]=sum;
#if AUDIT
        uint wanted=r+1==h?base[5]:meta[r+1].y;
        checks[outRow]=uint(cur.y+((pos+31)>>5)!=wanted);
#endif
    }
}

#include <metal_simdgroup_matrix>
// Four SIMD groups process 32 input residues and 16 output rows.
// The interleaved suffix is contiguous across all 344 steps of one SIMD group.
kernel void across(device const uint* base [[buffer(0)]],device const float *x [[buffer(1)]],device float *y [[buffer(2)]],
                 constant uint4& cfg [[buffer(3)]],
#if AUDIT
                 device ushort *trace [[buffer(5)]],device uint *checks [[buffer(6)]],
                 device uint *prediction [[buffer(7)]],
#endif
                 uint tg [[threadgroup_position_in_grid]],uint warp [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]){
    threadgroup float partial[32*16];
    base+=cfg.w;
    const uint h=11008,d=2048,n=base[4],stream=tg*4+warp;
    device const ushort *map=(device const ushort *)(base+272);
    device const uint *parameters=(device const uint *)(map+h);
    device const ushort *panels=(device const ushort *)(parameters+h);
    device const uint *other=(device const uint *)(panels+h/8);
    device const ushort *column=(device const ushort *)(other+128);
    device const half *basis=(device const half *)(column+d);
    device const uint *rows=(device const uint *)(basis+64*d);
    device const uint *addresses=rows+24*n;
    device const uchar *tags=(device const uchar *)(addresses+512);
    uint address=addresses[stream],pos=0;
    device const uint *tail=(device const uint *)(tags+128*8*(2*h-n))+address;
    uint row=((lane>>1)&3)+(lane>>4)*4,c=(lane&1)*2+((lane>>3)&1)*4;
    uint offset=warp*8+row;
    uint col=tg*16+c;
    simdgroup_half8x8 b[8][2];
    #pragma clang loop unroll(full)
    for(uint k=0;k<8;k++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++)simdgroup_load(b[k][j],basis+8*k*d+16*tg+8*j,d);
    }
    float2 s[2]={0,0};
    for(uint i=offset;i<h;i+=32){
        uint key=map[i],r=key&32767u,param=parameters[i],panel=panels[i/8];
        bool pred=(key>>15)!=0;
        uint before=pred?r:i-r;
        device const uchar *src=tags+8*(tg*(2*h-n)+2*i-before);
        uint pair0=pred?src[c/2]:uint(src[c])+(uint(src[c+1])<<8);
        uint pair1=pred?src[4+c/2]:uint(src[c+8])+(uint(src[c+9])<<8);
        uint fields[6];
        device const uint *arow=rows+24*(pred?r:0)+6*(c/2);
        #pragma clang loop unroll(full)
        for(uint z=0;z<6;z++)fields[z]=arow[z];
        simdgroup_half8x8 a[8];
        #pragma clang loop unroll(full)
        for(uint k=0;k<8;k++){
            uint j=(24*k)>>5,q=(24*k)&31;
            uint pair=fields[j]>>q;
            if(q>8)pair|=fields[j+1]<<(32-q);
            a[k].thread_elements()[0]=half(int(pair<<20)>>20);
            a[k].thread_elements()[1]=half(int(pair<<8)>>20);
        }
        float2 dots[2];
        if(!(panel&32768)){
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                simdgroup_float8x8 p=make_filled_simdgroup_matrix<float,8,8>(0.f);
                #pragma clang loop unroll(full)
                for(uint k=0;k<8;k++)simdgroup_multiply_accumulate(p,a[k],b[k][j],p);
                dots[j]=float2(p.thread_elements()[0],p.thread_elements()[1]);
            }
        }else{
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                int2 total=0;
                #pragma clang loop unroll(full)
                for(uint k=0;k<8;k+=2){
                    simdgroup_float8x8 p=make_filled_simdgroup_matrix<float,8,8>(0.f);
                    simdgroup_multiply_accumulate(p,a[k],b[k][j],p);
                    simdgroup_multiply_accumulate(p,a[k+1],b[k+1][j],p);
                    total+=int2(p.thread_elements()[0],p.thread_elements()[1]);
                }
                dots[j]=float2(total);
            }
        }
        uint2 value[2],length[2],sign[2];
        uint sd=param&65535u;
        uint counts=0;
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint pair=j?pair1:pair0,addr=col+8*j;
            uint2 item;
            if(pred){
                float scale=as_type<float>(uint(127+(int(param<<8)>>24))<<23);
                uint2 f=as_type<uint2>(dots[j]*scale);
                uint2 z=(f+32767u+((f>>16)&1u))>>16;
                uint2 mag=z&32767u,g=uint2(clamp(((int2(mag)-int(sd))>>6)+5,0,15));
                item=uint2(base[16+g.x*16+(pair&15)],base[16+g.y*16+(pair>>4)]);
                value[j]=item+max(mag,sd);
                sign[j]=z&32768u;
#if AUDIT
                prediction[r*d+addr]=z.x;prediction[r*d+addr+1]=z.y;
#endif
            }else{
                uint2 code=uint2(pair,pair>>8);
                item=uint2(other[code.x&127],other[code.y&127]);
                value[j]=item+param+uint2(column[addr],column[addr+1]);
                sign[j]=(code&128u)<<8;
            }
            length[j]=item>>16;
            counts+=(length[j].x+length[j].y)<<(16*j);
        }
        uint pref=simd_prefix_exclusive_sum(counts);
        uint allbits=simd_broadcast(pref+counts,ushort(31));
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint loc=pos+(j==0?(pref&65535):(allbits&65535)+(pref>>16));
            uint word=min(loc>>5,base[7]-address);
            uint seq=uint((ulong(tail[word])|(ulong(tail[word+1])<<32))>>(loc&31));
            uint2 extra=uint2(seq,seq>>length[j].x)&((uint2(1u)<<length[j])-1u);
            uint2 exact=((value[j]+extra)&(pred?65535u:32767u))^sign[j];
#if AUDIT
            trace[(col+8*j)*h+i]=ushort(exact.x);trace[(col+8*j+1)*h+i]=ushort(exact.y);
#endif
            s[j]=fma(as_type<float2>(exact<<16),float2(x[i]),s[j]);
        }
        pos+=(allbits&65535)+(allbits>>16);
    }
#if AUDIT
    if(!lane)checks[stream]=uint(address+((pos+31)>>5)!=(stream==511?base[7]:addresses[stream+1]));
#endif
    #pragma clang loop unroll(full)
    for(uint j=0;j<2;j++){
        partial[(c+8*j)*32+offset]=s[j].x;
        partial[(c+8*j+1)*32+offset]=s[j].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(uint j=warp;j<16;j+=4){
        float dot=finish(partial[j*32+lane]);
        if(!lane)y[tg*16+j]=dot;
    }
}

// Per-position byte = sign and seven-bit label. All remaining information is in the suffix stream.
// All four lengths in a lane are available at once, independently of other corrections.
kernel void phase8(device const uint* base [[buffer(0)]],device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                 constant uint4& cfg [[buffer(3)]],
#if AUDIT
                 device ushort *trace [[buffer(5)]], device uint *checks [[buffer(6)]],
#endif
                 uint tid [[thread_position_in_grid]]) {
    uint r=tid>>5,lane=tid&31,h=cfg.x,d=cfg.y;
    base+=cfg.w;
    device const uint *book=base+8;
    device const ushort *col=(device const ushort *)(book+1024);
    device const uint *meta=book+1024+d/2;
    device const uint *offsets=meta+h;
    uint stride=d==2048?5:2;
    device const uint *payload=offsets+((h+(1u<<stride)-1)>>stride);
    uint v0=meta[r];
    uint scale=(v0>>20)+base[6]+8;
    device const uint *low=payload+r*d/4;
    device const uint *tail=payload+h*(d/4);
    uint pos=offsets[r>>stride]+(v0&1048575);
    float sum=0;
    for(uint tile=0;tile<d;tile+=256){
        uint v[2],tag[8],length[2];
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint j=tile/4+lane+32*g;
            v[g]=low[j];
            uint len=0;
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint pivot=(scale+col[tile+lane+128*g+32*k])&32752;
                uint cell=book[((pivot&112)<<3)+((v[g]>>(8*k))&127)]+pivot;
                len+=cell>>16;
                tag[4*g+k]=cell;
            }
            length[g]=len;
        }
        uint counts=length[0]+(length[1]<<16);
        uint pref=simd_prefix_exclusive_sum(counts);
        uint both=simd_broadcast(pref+counts,ushort(31));
        uint start=pos;
        pos+=(both&65535u)+(both>>16);
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint which=start+(g==0?(pref&65535u):(both&65535u)+(pref>>16));
            uint a=tag[4*g]>>16,b=tag[4*g+1]>>16,c=tag[4*g+2]>>16;
            uint mid=which+a+b, loc=mid>>5,rshift=mid&31;
            // Each pair fits in 30 bits. prev[31] is the bit before mid.
            // If mid=0 the previous word is in the tag block, which is always present.
            uint bottom=payload[h*(d/4)+loc-1];
            uint prev=uint((ulong(bottom)|(ulong(tail[loc])<<32))>>rshift);
            uint next=uint((ulong(tail[loc])|(ulong(tail[loc+1])<<32))>>rshift);
            uint seq[4]={prev>>((32-a-b)&31),prev>>((32-b)&31),next,next>>c};
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint j=tile+lane+128*g+32*k;
                uint cell=tag[4*g+k],window=seq[k];
                uint value=cell+(window&((1u<<(cell>>16))-1u));
                uint sign=((v[g]>>(8*k))&128u)<<24;
                uint fb=((value&32767u)<<16)|sign;
#if AUDIT
                trace[r*d+j]=ushort(fb>>16);
#endif
                sum=fma(as_type<float>(fb),x[j],sum);
            }
        }
    }
    sum=finish(sum);
    if(!lane){
        y[r]=sum;
#if AUDIT
        uint wanted=r+1==h?base[7]:offsets[(r+1)>>stride]+(meta[r+1]&1048575);
        checks[r]=uint(pos!=wanted);
#endif
    }
}

// Per-position byte = sign and seven-bit label. All remaining information is in the suffix stream.
// All four lengths in a lane are available at once, independently of other corrections.
kernel void vocab(device const uint* base [[buffer(0)]],device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                 constant uint4& cfg [[buffer(3)]],
#if AUDIT
                 device ushort *trace [[buffer(5)]], device uint *checks [[buffer(6)]],
#endif
                 uint tid [[thread_position_in_grid]]) {
    base+=cfg.w;
    uint outputRow=tid>>5,lane=tid&31,h=base[4],d=cfg.y;
    uint2 entry=((device const uint2 *)(base+8))[outputRow>>5];
    uint flag=1u<<(outputRow&31);
    uint prefix=entry.y+popcount(entry.x&(flag-1));
    uint r=(entry.x&flag)?base[8+cfg.x/16+prefix]:outputRow-prefix;
    base+=11656;
    device const uint *book=base+8;
    device const ushort *col=(device const ushort *)(book+1024);
    device const uint *meta=book+1024+d/2;
    device const uint *offsets=meta+h;
    uint stride=d==2048?5:2;
    device const uint *payload=offsets+((h+(1u<<stride)-1)>>stride);
    uint v0=meta[r];
    uint scale=(v0>>20)+base[6]+8;
    device const uint *low=payload+r*d/4;
    device const uint *tail=payload+h*(d/4);
    uint pos=offsets[r>>stride]+(v0&1048575);
    float sum=0;
    for(uint tile=0;tile<d;tile+=256){
        uint v[2],tag[8],length[2];
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint j=tile/4+lane+32*g;
            v[g]=low[j];
            uint len=0;
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint pivot=(scale+col[tile+lane+128*g+32*k])&32752;
                uint cell=book[((pivot&112)<<3)+((v[g]>>(8*k))&127)]+pivot;
                len+=cell>>16;
                tag[4*g+k]=cell;
            }
            length[g]=len;
        }
        uint counts=length[0]+(length[1]<<16);
        uint pref=simd_prefix_exclusive_sum(counts);
        uint both=simd_broadcast(pref+counts,ushort(31));
        uint start=pos;
        pos+=(both&65535u)+(both>>16);
        #pragma clang loop unroll(full)
        for(uint g=0;g<2;g++){
            uint which=start+(g==0?(pref&65535u):(both&65535u)+(pref>>16));
            uint a=tag[4*g]>>16,b=tag[4*g+1]>>16,c=tag[4*g+2]>>16;
            uint mid=which+a+b, loc=mid>>5,rshift=mid&31;
            // Each pair fits in 30 bits. prev[31] is the bit before mid.
            // If mid=0 the previous word is in the tag block, which is always present.
            uint bottom=payload[h*(d/4)+loc-1];
            uint prev=uint((ulong(bottom)|(ulong(tail[loc])<<32))>>rshift);
            uint next=uint((ulong(tail[loc])|(ulong(tail[loc+1])<<32))>>rshift);
            uint seq[4]={prev>>((32-a-b)&31),prev>>((32-b)&31),next,next>>c};
            #pragma clang loop unroll(full)
            for(uint k=0;k<4;k++){
                uint j=tile+lane+128*g+32*k;
                uint cell=tag[4*g+k],window=seq[k];
                uint value=cell+(window&((1u<<(cell>>16))-1u));
                uint sign=((v[g]>>(8*k))&128u)<<24;
                uint fb=((value&32767u)<<16)|sign;
#if AUDIT
                trace[r*d+j]=ushort(fb>>16);
#endif
                sum=fma(as_type<float>(fb),x[j],sum);
            }
        }
    }
    sum=finish(sum);
    if(!lane){
        y[outputRow]=sum;
#if AUDIT
        uint wanted=r+1==h?base[7]:offsets[(r+1)>>stride]+(meta[r+1]&1048575);
        checks[r]=uint(pos!=wanted);
#endif
    }
}
