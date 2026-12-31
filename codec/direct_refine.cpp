#include <stdint.h>
#include <vector>
#include <algorithm>
#include <cassert>
// Frozen lengths, exact cost of moving one scale independently. No extra per-weight signals.
extern "C" uint64_t improve(const uint16_t *w,int h,int d,int *rows,int *col,const uint8_t* bits){
    auto cost=[&](uint16_t v, int a){
        int anchor=(a+8)&~15;
        return bits[((anchor&112)<<11)+((v-anchor)&32767)];
    };
    constexpr int shift[]={0,-8,8,-16,16,-24,24,-32,32};
    constexpr int L=sizeof(shift)/sizeof(int);
    std::vector<uint32_t> table(d*L);
    for(int i=0;i<h;i++){
        int scores[L]={};
        for(int j=0;j<d;j++){
            int a=rows[i]+col[j];
            uint16_t v=w[i*d+j];
            for(int k=0;k<L;k++)scores[k]+=cost(v,a+shift[k]);
        }
        rows[i]+=shift[std::min_element(scores,scores+L)-scores];
        for(int j=0;j<d;j++){
            int a=rows[i]+col[j];
            uint16_t v=w[i*d+j];
            for(int k=0;k<L;k++)table[j*L+k]+=cost(v,a+shift[k]);
        }
    }
    uint64_t total=0;
    for(int j=0;j<d;j++){
        auto first=&table[j*L];
        auto best=std::min_element(first,first+L);
        col[j]+=shift[best-first];total+=*best;
    }
    return total;
}
