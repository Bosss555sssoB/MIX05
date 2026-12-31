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
#include <cassert>
#include "setup.hpp"
static bool valid(const Matrix& t){
    if(!t.data || t.nr<=0 || t.width<=0 || t.length<1)return false;
    if(t.mode==0)return 2ll*t.nr*t.width==t.length;
    if(t.length<64 || t.width%256)return false;
    const auto h=(const uint32_t*)t.data;
    if(t.mode==10)return !memcmp(h,"MMAREG12",8)&&t.nr==11008&&t.width==2048&&h[2]==11008&&h[3]==2048&&h[4]<11008;
    if(t.mode==11)return !memcmp(h,"CROSS016",8)&&t.nr==2048&&t.width==11008&&h[2]==2048&&h[3]==11008&&h[4]<11008;
    if(t.mode==8)return !memcmp(h,"PHASE008",8)&&h[2]==t.nr&&h[3]==t.width;
    if(h[2]!=t.nr||h[3]!=t.width)return false;
    if(t.mode==9)return !memcmp(h,"VOCAB032",8) && h[4]==149784 && h[5]==2152;
    if(t.mode==4)return !memcmp(h,"BF8DIR07",8);
    if(t.mode==7)return !memcmp(h,"PAIRX064",8);
    return false;
}
static void embedding(const Matrix& t,int id,float* dst){
    if(t.mode==9){input_word(t,id,dst);return;}
    assert(!t.mode);
    for(int i=0;i<t.width;i++)dst[i]=raw(t.data,id*t.width+i);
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
