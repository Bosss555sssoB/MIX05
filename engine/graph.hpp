enum {IN,Q,QB,K,KB,V,VB,O,POST,GATE,UP,DOWN,FIELDS};
namespace metalq {
using Buf=id<MTLBuffer>;
using Enc=id<MTLComputeCommandEncoder>;
struct Slice{
    Buf v;
    size_t off;
    Slice(Buf data,size_t b=0):v(data),off(b){}
};
enum {RMS,SKIP,APPLY,PREP,ATTN};
static void launch(Enc e,int op,int n,int block,std::initializer_list<Slice> args,int pos=-1){
    [e setComputePipelineState:ops[op]];
    int index=0;
    for(auto &a:args){
        [e setBuffer:a.v offset:a.off atIndex:index];index++;
    }
    if(pos>=0)[e setBytes:&pos length:4 atIndex:index];
    [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(block,1,1)];
    dispatches++;
}
static void multiply(Enc e, const Matrix &m,Buf x,Slice y){
    auto &t=tables[&m-base];
    check(x.length>=4*m.width && y.off+4*m.nr<=y.v.length,"mv bounds");
    int which=m.mode==0?0:m.mode==4?1:m.mode==10?2:m.mode==11?3:m.mode==9?4:m.mode==8?6:5;
    [e setComputePipelineState:pipes[which]];
    [e setBuffer:t.weights offset:t.offset atIndex:0];
    [e setBuffer:x offset:0 atIndex:1];
    [e setBuffer:y.v offset:y.off atIndex:2];
    [e setBytes:t.args length:sizeof(t.args) atIndex:3];

    if(which==3){
        [e dispatchThreadgroups:MTLSizeMake(128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }else if(which==2){
        uint32_t n=((const uint32_t*)m.data)[4];
        uint32_t groups=((n+7)/8+m.nr-n+3)/4;
        [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }else [e dispatchThreads:MTLSizeMake(m.nr*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    dispatches++;
}
struct Model {
    Matrix* arrays;
    int seq;
    double theta;
    Buf state,scratch,query,out,gate,up,keys,values,c,s,lm,params;
    std::vector<size_t> addr;
    Model(Matrix* a,int capacity,double th):arrays(a),seq(capacity),theta(th){
        constexpr int count=2+36*FIELDS;
        size_t bytes=0;
        for(int i=0;i<count;i++){
            addr.push_back(bytes);
            if(a[i].nr==1)bytes+=4*a[i].width;
        }
        params=allocate(bytes);
        for(int i=0;i<count;i++)if(a[i].nr==1){
            auto dst=(float*)((Byte*)params.contents+addr[i]);
            for(int j=0;j<a[i].width;j++)dst[j]=raw(a[i].data,j);
        }
        state=allocate(8192);scratch=allocate(8192);query=allocate(8192);out=allocate(8192);
        gate=allocate(11008*4);up=allocate(11008*4);
        keys=allocate(36*seq*1024);values=allocate(36*seq*1024);
        c=allocate(256);s=allocate(256);lm=allocate(4*a[0].nr);
    }
    Slice parameter(const Matrix& m){return {params,addr[&m-arrays]};}
    int step(int token,int pos,float *logits){@autoreleasepool{
        if(pos<0||pos>=seq||token<0||token>=arrays[0].nr||!logits)return -2;
        embedding(arrays[0],token,(float*)state.contents);
        for(int i=0;i<64;i++){
            float phi=pos*float(std::pow(theta,-2.0*i/128));
            ((float*)c.contents)[i]=std::cos(phi);((float*)s.contents)[i]=std::sin(phi);
        }
        auto cb=[queue commandBuffer];
        auto e=[cb computeCommandEncoder]; // serial dispatch, tracked hazards
        for(int i=0;i<36;i++){
            auto *w=arrays+2+i*FIELDS;
            size_t layer=i*seq*1024;
            Slice kt(keys,layer+pos*1024),vt(values,layer+pos*1024);
            launch(e,RMS,256,256,{state,scratch,parameter(w[IN])});
            multiply(e,w[Q],scratch,query);multiply(e,w[K],scratch,kt);multiply(e,w[V],scratch,vt);
            launch(e,PREP,1024,128,{query,kt,vt,parameter(w[QB]),parameter(w[KB]),parameter(w[VB]),c,s});
            launch(e,ATTN,2048,128,{query,{keys,layer},{values,layer},out},pos);
            multiply(e,w[O],out,scratch);
            launch(e,SKIP,2048,128,{state,scratch});
            launch(e,RMS,256,256,{state,scratch,parameter(w[POST])});
            multiply(e,w[GATE],scratch,gate);multiply(e,w[UP],scratch,up);
            launch(e,APPLY,11008,128,{gate,up});
            multiply(e,w[DOWN],gate,scratch);
            launch(e,SKIP,2048,128,{state,scratch});
        }
        launch(e,RMS,256,256,{state,scratch,parameter(arrays[1])});
        multiply(e,arrays[0],scratch,lm);
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        check(cb.status==MTLCommandBufferStatusCompleted,"execution",cb.error);
        gpuSeconds+=cb.GPUEndTime-cb.GPUStartTime;batches++;
        memcpy(logits,lm.contents,lm.length);
        int top=0;
        for(int i=0;i<arrays[0].nr;i++){
            if(!std::isfinite(logits[i]))return -3;
            if(logits[i]>logits[top])top=i;
        }
        return top;
    }}
};
}
using metalq::Model;
extern "C" void* create_model(Matrix* a,int d,int f,int nl,int nh,int nk,int seq,float eps,double theta,int parts){
    if(!a||nl!=36||nh!=16||nk!=2||d!=2048||f!=11008||seq<1||seq>512||eps!=1.e-6f)return nullptr;
    for(int i=0;i<2+nl*FIELDS;++i)if(!valid(a[i]))return nullptr;
    metalq::setup(a,2+nl*FIELDS);
    try{return new Model(a,seq,theta);}catch(...){return nullptr;}
}
