#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "../meter.hpp"
#include <utility>
#include <cassert>
namespace metalq {
struct Area {const Byte *p; size_t length; id<MTLBuffer> memory;};
struct Tensor {id<MTLBuffer> weights,patch; size_t offset; uint32_t args[5];};
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipes[2];
static id<MTLComputePipelineState> ops[5];
static std::vector<Area> areas;
static std::vector<Tensor> tables;
static const Matrix* base;
static unsigned long long batches=0,dispatches=0,patchBytes=0;
static double gpuSeconds=0;
static void check(bool ok, const char* text, NSError* err=nil){
    if(!ok){fprintf(stderr,"Metal %s %s\n",text,err?err.localizedDescription.UTF8String:"");fflush(stderr);std::exit(24);}
}
extern "C" int prepare_gpu(const char *src,void **p,size_t *sz,int count){@autoreleasepool{
    dev=MTLCreateSystemDefaultDevice();
    if(!dev)return -1;
    check(dev.hasUnifiedMemory,"unified memory required");
    queue=[dev newCommandQueue];check(queue!=nil,"queue");
    NSError* err=nil;
    MTLCompileOptions* opts=[MTLCompileOptions new];
    if(@available(macOS 15.0,*))opts.mathMode=MTLMathModeSafe;
    else opts.fastMathEnabled=NO;
    auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&err];
    check(lib!=nil,"compiler",err);
    for(int k=0;k<2;k++){
        auto fn=[lib newFunctionWithName:k?@"runs":@"raw4"];
        check(fn!=nil,"kernel");
        pipes[k]=[dev newComputePipelineStateWithFunction:fn error:&err];
        check(pipes[k] && pipes[k].threadExecutionWidth==32,"32 lanes",err);
    }
    NSString* names[] = {@"rms",@"skip",@"applygate",@"prep",@"attn"};
    for(int k=0;k<5;k++){
        auto fn=[lib newFunctionWithName:names[k]];
        check(fn!=nil,"aux kernel");
        ops[k]=[dev newComputePipelineStateWithFunction:fn error:&err];
        check(ops[k] && ops[k].threadExecutionWidth==32,"32 lanes aux",err);
    }
    const size_t page=getpagesize();
    for(int i=0;i<count;i++){
        size_t n=(sz[i]+page-1)/page*page;
        check((uintptr_t)p[i]%page==0 && n<=dev.maxBufferLength,"mapping length");
        auto mem=[dev newBufferWithBytesNoCopy:p[i] length:n options:MTLResourceStorageModeShared deallocator:nil];
        check(mem && mem.contents==p[i],"no-copy weights");
        areas.push_back({(const Byte*)p[i],sz[i],mem});
    }
    return 0;
}}
static id<MTLBuffer> allocate(size_t n){
    auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    check(b!=nil,"allocation");return b;
}
static void setup(Matrix *a,int count){@autoreleasepool{
    base=a;
    tables.resize(count);
    size_t maxx=0,maxy=0;
    for(int i=0;i<count;++i){
        auto &m=a[i];
        if(m.nr==1)continue;
        check(m.mode==0 || m.mode==1,"unsupported format");
        auto &t=tables[i];
        for(auto &v:areas){
            auto diff=uintptr_t(m.data)-uintptr_t(v.p);
            if(diff>=v.length || size_t(m.length)>v.length-diff)continue;
            t.weights=v.memory;
            size_t start=diff+(m.mode?5:0);
            t.offset=start/256*256;
            t.args[4]=start-t.offset;
        }
        check(t.weights!=nil && m.width%32==0 && m.width<65535 && (m.mode||t.args[4]%2==0),"matrix data");
        t.args[0]=m.nr;t.args[1]=m.width;t.args[2]=m.mode?m.data[0]:0;t.args[3]=m.nr*m.width;
        maxx=std::max(maxx,size_t(m.width));maxy=std::max(maxy,size_t(m.nr));
        if(!m.mode)continue;
        uint32_t count=count32(m.data+1),n=t.args[3];
        const Byte* exc=m.data+5+n+n/2;
        size_t bytes=4ull*(m.nr+1+count);
        patchBytes+=bytes;t.patch=allocate(bytes);
        auto idx=(uint32_t*)t.patch.contents;
        uint32_t j=0;
        for(int r=0;r<m.nr;r++){
            idx[r]=m.nr+1+j;
            while(j<count&&count32(exc+5*j)<unsigned((r+1)*m.width)){
                uint32_t col=count32(exc+5*j)-r*m.width;
                idx[m.nr+1+j]=col|(uint32_t(exc[5*j+4])<<16);
                ++j;
            }
        }
        check(j==count,"patch count");idx[m.nr]=m.nr+1+j;
    }
}}
extern "C" void gpu_report(){@autoreleasepool{
    meterm4::sample(dev).print();
    fprintf(stderr,"{\"device\":\"%s\",\"batches\":%llu,\"dispatches\":%llu,\"patch_bytes\":%llu,\"gpu_seconds\":%.8f}\n",dev.name.UTF8String,batches,dispatches,patchBytes,gpuSeconds);
}}
extern "C" void gpu_done(){@autoreleasepool{
    tables.clear();areas.clear();base=nullptr;
    queue=nil;for(auto &op:ops)op=nil;for(auto &p:pipes)p=nil;dev=nil;
}}
}
