#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "meter.hpp"
#include <utility>
#include <cassert>
namespace metalq {
struct Area {const Byte *p; size_t length; id<MTLBuffer> memory;};
struct Tensor {id<MTLBuffer> weights,patch; size_t offset; uint32_t args[5];};
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipes[7];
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
    NSString* modes[]={@"raw4",@"direct8",@"lowrank",@"across",@"vocab",@"paired",@"phase8"};
    for(int k=0;k<7;k++){
        auto fn=[lib newFunctionWithName:modes[k]];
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
        check(m.mode==0 || (m.mode==4 || (m.mode>=7 && m.mode<=11)),"unsupported format");
        auto &t=tables[i];
        for(auto &v:areas){
            auto diff=uintptr_t(m.data)-uintptr_t(v.p);
            if(diff>=v.length || size_t(m.length)>v.length-diff)continue;
            t.weights=v.memory;
            size_t start=diff;
            t.offset=start/256*256;
            t.args[4]=start-t.offset;
        }
        check(t.weights!=nil && m.width%32==0 && m.width<65535 && (t.args[4]%(m.mode?4:2)==0),"matrix data");
        t.args[0]=m.nr;t.args[1]=m.width;t.args[2]=uint32_t(m.length/4);t.args[3]=t.args[4]/4;
        maxx=std::max(maxx,size_t(m.width));maxy=std::max(maxy,size_t(m.nr));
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
