"""One real Qwen2.5 greedy generation run, Mac arm64. No remote code, ML libraries or file-backed weight maps."""
from pathlib import Path
import fcntl,json,sys,resource,ctypes as ct,os,time,hashlib,mmap,math,struct
D=Path(__file__).resolve().parent
def stop():
    if (D.parents[2]/'STOP').exists() or (D.parent.parent/'STOP').exists() or (D.parent/'STOP').exists() or (D/'STOP').exists():raise SystemExit('stop')
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def ptr(buf):return ct.addressof(ct.c_ubyte.from_buffer(buf))
P,I,L=ct.c_void_p,ct.c_int,ct.c_longlong
class Matrix(ct.Structure):
    _fields_=[('data',P),('length',L),('rows',I),('width',I),('mode',I)]
def native():
    if sys.platform!='darwin' or os.uname().machine!='arm64' or sys.byteorder!='little':raise RuntimeError('Apple Silicon required')
    lib=ct.CDLL(str(D/'whole.dylib'))
    for fn,types,out in [('present',[P,ct.c_size_t],L),('create_model',[P,I,I,I,I,I,I,ct.c_float,ct.c_double,I],P),('token_step',[P,I,I,P],I),('free_model',[P],None)]:
        f=getattr(lib,fn); f.argtypes=types;f.restype=out
    return lib
def address_book(cfg):
    assert cfg['model_type']=='qwen2' and cfg['hidden_act']=='silu' and cfg['tie_word_embeddings'] and not cfg.get('use_sliding_window') and not cfg.get('rope_scaling')
    d,h,kh,ff=map(cfg.get,['hidden_size','num_attention_heads','num_key_value_heads','intermediate_size'])
    assert h%kh==d%h==ff%32==d%32==0 and cfg.get('head_dim',d//h)==d//h
    kv=d//h*kh
    yield 'model.embed_tokens.weight',[cfg['vocab_size'],d]
    yield 'model.norm.weight',[d]
    for layer in range(cfg['num_hidden_layers']):
        pre='model.layers.'+str(layer)+'.'
        yield pre+'input_layernorm.weight',[d]
        for kind,n in [('q',d),('k',kv),('v',kv),('o',d)]:
            yield pre+'self_attn.'+kind+'_proj.weight',[n,d]
            if kind!='o':yield pre+'self_attn.'+kind+'_proj.bias',[n]
        yield pre+'post_attention_layernorm.weight',[d]
        for kind in ['gate','up','down']:
            yield pre+'mlp.'+kind+'_proj.weight',([d,ff] if kind=='down' else [ff,d])
def load(filename,size,checksum):
    stop()
    if filename.stat().st_size!=size:raise ValueError((filename,size))
    data=mmap.mmap(-1,size,flags=mmap.MAP_ANON|mmap.MAP_PRIVATE)
    with filename.open('rb',buffering=0) as f:
        # Avoid a redundant copy in the filesystem cache during a multi-GiB read.
        fcntl.fcntl(f,fcntl.F_NOCACHE,1)
        # Keep syscalls well below the macOS per-call limit.
        for start in range(0,size,32<<20):
            view=memoryview(data)[start:start+(32<<20)]
            if f.readinto(view)!=len(view):raise ValueError('truncated model')
    if hashlib.sha256(data).hexdigest()!=checksum:raise ValueError('bad checksum')
    return data
def weights(folder,ref,cfg,variant,choice):
    tensors={}
    owners=[]
    if variant=='raw':
        for name,expected in ref['shards'].items():
            data=load(folder/name,expected['bytes'],expected['sha256'])
            owners.append(data)
            n=int.from_bytes(data[:8],'little')+8
            if n>64<<20:raise ValueError('header')
            meta=json.loads(data[8:n]);meta.pop('__metadata__',None)
            for k,t in meta.items():
                lo,hi=t['data_offsets']
                if not (0<=lo<hi<=len(data)-n and t['dtype']=='BF16' and k not in tensors):raise ValueError(k)
                tensors[k]=(ptr(data)+n+lo,hi-lo,t['shape'],0)
    else:
        data=load(folder/choice['name'],choice['bytes'],choice['sha256'])
        owners.append(data)
        magic,n=struct.unpack_from('<8sQ',data)
        if magic!=b'M4MIX005' or n>64<<20:raise ValueError('magic')
        h=json.loads(data[16:16+n])
        for k,t in h['tensors'].items():
            where=16+n+t['offset']
            if t['offset']<0 or t['bytes']<=0 or where+t['bytes']>len(data):raise ValueError(k)
            tensors[k]=(ptr(data)+where,t['bytes'],t['shape'],t['mode'])
    table=[]
    for name,shape in address_book(cfg):
        p,n,s,m=tensors.pop(name)
        if s!=shape or m not in ((4,7,8,9,10,11) if len(shape)==2 and variant=='mix' else (0,)):raise ValueError((name,s,shape,m))
        table.append(Matrix(p,n,1 if len(shape)==1 else shape[0],shape[-1],m))
    if tensors:raise ValueError('unused tensors')
    return owners,(Matrix*len(table))(*table)
def run(directory,planpath,variant,logits_file):
    if not __debug__:raise SystemExit('run without -O')
    folder=Path(directory)
    plan=read(planpath); choice=plan['formats'][variant]
    if sha(folder/'config.json')!=plan['config_sha256']:raise ValueError('config')
    cfg=read(folder/'config.json')
    lib=native()
    start=time.perf_counter_ns()
    owners,table=weights(folder,plan,cfg,variant,choice)
    seq=plan['context']
    if max(len(p['ids'])+p['new_tokens'] for p in plan['prompts'])>seq:raise ValueError('capacity')
    if seq>cfg['max_position_embeddings']:raise ValueError('context limit')
    lib.prepare_gpu.argtypes=[ct.c_char_p,P,P,I]
    lib.prepare_gpu.restype=I
    lib.gpu_report.restype=lib.gpu_done.restype=None
    a=(P*len(owners))(*(ptr(b) for b in owners))
    sizes=(ct.c_size_t*len(owners))(*(len(b) for b in owners))
    if lib.prepare_gpu((D/'whole.metal').read_bytes(),a,sizes,len(owners)):raise RuntimeError('No Metal device')
    ctx=lib.create_model(table,cfg['hidden_size'],cfg['intermediate_size'],cfg['num_hidden_layers'],cfg['num_attention_heads'],cfg['num_key_value_heads'],seq,cfg['rms_norm_eps'],cfg['rope_theta'],plan['splits'])
    if not ctx:raise RuntimeError('invalid layout')
    total=sum(map(len,owners))
    def pages():
        return sum(lib.present(ptr(b),len(b)) for b in owners)
    if total!=choice['bytes']:raise ValueError('model size')
    # Fault in every anonymous page on both paths before starting inference.
    # This belongs to load time. Never refresh pages during timed generation.
    stride=os.sysconf('SC_PAGE_SIZE')
    touch=0
    for b in owners:
        for i in range(0,len(b),stride):touch^=b[i]
    for retry in range(3):
        if pages()==total:break
        for b in owners:
            for i in range(0,len(b),stride):touch^=b[i]
    present=[pages()]
    lib.gpu_report()
    load_ns=time.perf_counter_ns()-start
    if present[0]!=total:raise RuntimeError(('weight pages unavailable',present[0],total))
    prompts=[]
    vocab=cfg['vocab_size']
    buf=bytearray(vocab*4)
    num=0
    before=resource.getrusage(resource.RUSAGE_SELF)
    with Path(logits_file).open('xb',buffering=0) as out:
        for p in plan['prompts']:
            ids=p['ids'];tokens=[];n=p['new_tokens']
            times=[];hs=hashlib.sha256()
            # Positions restart at zero. Every KV entry is overwritten before it is read.
            for pos in range(len(ids)+n-1):
                stop()
                tok=ids[pos] if pos<len(ids) else tokens[-1]
                target=ptr(buf)
                start=time.perf_counter_ns()
                top=lib.token_step(ctx,tok,pos,target)
                times.append(time.perf_counter_ns()-start)
                if top<0 or top>=vocab:raise ValueError(('invalid logits',top))
                if out.write(buf)!=len(buf):raise ValueError('logits')
                hs.update(buf);num+=1
                if pos>=len(ids)-1:
                    tokens.append(top)
                    if top in plan['eos']:break
            if variant=="mix":print("completed",num,hs.hexdigest(),file=sys.stderr,flush=True)
            present.append(pages())
            lib.gpu_report()
            prompts.append(dict(prompt=p['text'],ids=ids,output=tokens,first_ns=sum(times[:len(ids)]),decode_ns=times[len(ids):],all_steps_ns=times,logit_sha256=hs.hexdigest()))
    after=resource.getrusage(resource.RUSAGE_SELF)
    peak=rss()
    lib.free_model(ctx)
    lib.gpu_done()
    durations=[t for p in prompts for t in p['decode_ns']]
    if not durations:raise ValueError('empty decode')
    result=dict(mode=variant,process=os.getpid(),load_and_sha_ns=load_ns,peak_rss=peak,page_check=touch,model_bytes=total,resident_checks=present,
                fully_resident=all(v==total for v in present),major_faults=after.ru_majflt-before.ru_majflt,swaps=after.ru_nswap-before.ru_nswap,
                positions=num,logit_count=num*vocab,logit_sha256=sha(logits_file),decode_steps=len(durations),
                decode_seconds=sum(durations)/1e9,tokens_per_second=1e9*len(durations)/sum(durations),
                first_seconds=sum(v['first_ns'] for v in prompts)/1e9,prompts=prompts)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':run(*sys.argv[1:])
