// Greedy, token-at-a-time Qwen2.5 decoder. Same math and cache for every weight format.
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
#include <cstdint>
#include <unistd.h>
#include <new>
#include <limits>
using Byte=unsigned char;
extern "C" void rows(int,const Byte*,int,int,const float*,float*,int,int);
extern "C" void rows_hi(int,const Byte*,int,int,const float*,float*,int,int);
struct Matrix { const Byte *data; long long length; int nr, width, mode; };
static unsigned count32(const Byte* src){uint32_t x;std::memcpy(&x,src,4);return x;}
static float bf(unsigned word){uint32_t u=word<<16;float x;std::memcpy(&x,&u,4);return x;}
static float raw(const Byte* data,int i){return bf(data[2*i]+256u*data[2*i+1]);}
static bool valid(const Matrix& t){
    if(!t.data||t.nr<1||t.width<1||t.nr>1000000||t.width>32768)return false;
    long long n=1LL*t.nr*t.width;
    if(t.mode==0)return 2*n==t.length;
    if((t.mode!=1&&t.mode!=2)||t.length<5||n>INT32_MAX||t.width%32||t.data[0]>(t.mode==1?240:120))return false;
    unsigned ex=count32(t.data+1);
    if(5+3*n/2+5LL*ex!=t.length||ex>n)return false;
    const Byte *records=t.data+5+3*n/2;
    int64_t prior=-1;
    for(unsigned j=0;j<ex;++j){
        auto idx=count32(records+5LL*j);
        if(idx<=prior||idx>=n)return false;
        prior=idx;
    }
    return true;
}
static void embedding(const Matrix& t,int id,float* dst){
    int start=id*t.width;
    if(t.mode==0){
        for(int i=0;i<t.width;++i)dst[i]=raw(t.data,start+i);
        return;
    }
    const Byte* f=t.data+5;
    const Byte* e=f+t.nr*t.width;
    const Byte* records=e+t.nr*t.width/2;
    for(int j=0;j<t.width;++j){
        int i=j+start;
        if(t.mode==2){
            unsigned code=(e[(i>>5)*16+(i&15)]>>((i&16)?4:0))&15;
            dst[j]=bf(f[i] | ((t.data[0]+(code&7))<<8) | ((code&8)<<12));
            continue;
        }
        unsigned exp=t.data[0]+((e[i/2]>>((i&1)*4))&15);
        dst[j]=bf(((f[i]&128u)<<8)|(exp<<7)|(f[i]&127u));
    }
    int lo=0,hi=count32(t.data+1);
    while(lo<hi){
        int mid=(lo+hi)/2;
        if(count32(records+5LL*mid)<unsigned(start))lo=mid+1;else hi=mid;
    }
    for(int j=lo;j<int(count32(t.data+1));++j){
        int i=count32(records+5LL*j);
        if(i>=start+t.width)break;
        dst[i-start]=t.mode==2 ? bf(f[i]|(unsigned(records[5LL*j+4])<<8)) : bf(((f[i]&128u)<<8)|(unsigned(records[5LL*j+4])<<7)|(f[i]&127u));
    }
}
#include "bridge.hpp"
#include "graph.hpp"
extern "C" int token_step(void* m,int token,int pos,float* logits){
    return static_cast<Model*>(m)->step(token,pos,logits);
}
extern "C" void free_model(void* m){delete static_cast<Model*>(m);}
extern "C" long long present(const Byte *buf,size_t n){
    long ps=sysconf(_SC_PAGESIZE);
    std::vector<char> bit(16384);
    long long total=0;
    while(n){
        size_t len=std::min(n,size_t(ps)*bit.size());
        if(mincore(const_cast<Byte*>(buf),len,bit.data()))return -1;
        for(size_t j=0;j<len;j+=ps)if(bit[j/ps]&MINCORE_INCORE)total+=std::min(size_t(ps),len-j);
        buf+=len;n-=len;
    }
    return total;
}
