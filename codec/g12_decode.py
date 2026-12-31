"""Standalone G12BF16! shard restore. Binary stdout, integrity diagnostics on stderr."""
import argparse,base64,hashlib,json,math,os,struct,sys
import numpy as np

WORDS=524288
PATCH=np.dtype([('pos','<u4'),('exp','u1')])

def get(fd,start,n):
    b=os.pread(fd,n,start)
    if len(b)!=n:raise ValueError('truncated archive')
    return b

def index(fd):
    magic,size=struct.unpack('<8sQ',get(fd,0,16))
    if magic!=b'G12BF16!' or size>(64<<20):raise ValueError('bad G12 header')
    data=json.loads(get(fd,16,size))
    at=16+size
    nbytes=os.fstat(fd).st_size-at
    cursor=0
    aliases={}
    for rec in sorted(data['tensors'].values(),key=lambda entry:entry['offset']):
        off=rec['offset']
        if off in aliases:
            if rec!=aliases[off]:raise ValueError('bad alias')
        else:
            if off!=cursor or rec['bytes']<=0:raise ValueError('bad payload layout')
            aliases[off]=rec
            cursor+=rec['bytes']
    if cursor!=nbytes:raise ValueError('bad archive size')
    return data,at

def matrix(fd,start,size,n,high):
    base,k=struct.unpack('<BI',get(fd,start,5))
    if base>(120 if high else 240) or n%(32 if high else 2) or n>=1<<32 or k>n or 5+n+n//2+5*k!=size:
        raise ValueError('bad G12 matrix header')
    a=start+5
    b=a+n
    tail=b+n//2
    batch=np.empty(0,dtype=PATCH)
    prev=-1
    read=0
    step=max(1,WORDS//32)*32 if high else WORDS
    for i in range(0,n,step):
        end=min(n,i+step)
        length=end-i
        lower=np.frombuffer(get(fd,a+i,length),'u1')
        pairs=np.frombuffer(get(fd,b+i//2,length//2),'u1')
        e=np.empty(length,dtype='<u2')
        if high:
            lanes=e.reshape(-1,32)
            p=pairs.reshape(-1,16)
            lanes[:,:16]=(p&7)+base+((p&8)<<4)
            lanes[:,16:]=((p>>4)&7)+base+(p&128)
        else:
            e[::2]=(pairs&15)+base
            e[1::2]=(pairs>>4)+base
        while len(batch) or read<k:
            if not len(batch):
                take=min(32768,k-read)
                batch=np.frombuffer(get(fd,tail+5*read,5*take),dtype=PATCH)
                read+=take
                pos=batch['pos']
                exp=batch['exp'].astype('i2')
                if high:exp&=127
                if (int(pos[0])<=prev or int(pos[-1])>=n or np.any(pos[1:]<=pos[:-1])
                        or np.any((exp>=base)&(exp<=base+(7 if high else 15)))):
                    raise ValueError('bad G12 exception order or value')
                prev=int(pos[-1])
            count=int(batch['pos'].searchsorted(end))
            if not count:break
            patch=batch[:count]
            relative=patch['pos'].astype('i8')-i
            expected=base+(patch['exp']&128) if high else base
            if np.any(relative<0) or np.any(e[relative]!=expected):
                raise ValueError('nonzero G12 exception placeholder')
            e[relative]=patch['exp']
            batch=batch[count:]
        if high:
            e<<=8
            e|=lower
        else:
            e<<=7
            e|=lower&127
            e|=(lower.astype('<u2')&128)<<8
        yield memoryview(e).cast('B')
    if len(batch) or read!=k:raise ValueError('unused exceptions')

def restore(path,name,out,high=False):
    with open(path,'rb') as f:
        fd=f.fileno()
        data,start=index(fd)
        shard=data['shards'][name]
        original=base64.b64decode(shard['header_b64'],validate=True)
        if len(original)<8 or struct.unpack_from('<Q',original)[0]!=len(original)-8:
            raise ValueError('bad safetensors prefix')
        entries=json.loads(original[8:])
        entries.pop('__metadata__',None)
        state=hashlib.sha256()
        def send(b):
            if out.write(b)!=len(b):raise OSError('incomplete stream write')
            state.update(b)
        send(original)
        cursor=0
        for key in sorted(entries,key=lambda k:entries[k]['data_offsets'][0]):
            entry=entries[key]
            lo,hi=entry['data_offsets']
            desc=data['tensors'][key]
            shape=desc['shape']
            n=math.prod(shape)
            if (entry['dtype']!='BF16' or shape!=entry['shape'] or n<=0 or
                    lo!=cursor or hi-lo!=2*n):raise ValueError(('bad tensor',key))
            at=start+desc['offset']
            if desc['mode']==0 and len(shape)==1 and desc['bytes']==2*n:
                for pos in range(0,2*n,2*WORDS):
                    send(get(fd,at+pos,min(2*WORDS,2*n-pos)))
            elif desc['mode'] in (1,2) and len(shape)==2:
                if high and desc['mode']!=2:raise ValueError('expected high-byte matrices')
                for chunk in matrix(fd,at,desc['bytes'],n,desc['mode']==2):send(chunk)
            else:raise ValueError(('unknown layout',key))
            cursor=hi
        out.flush()
        if cursor+len(original)!=shard['bytes'] or state.hexdigest()!=shard['sha256']:
            raise ValueError('restored shard byte count or SHA-256 mismatch')
        return state.hexdigest()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive')
    cli.add_argument('shard',nargs='?',help='Exact shard filename. Omit to list names.')
    cli.add_argument('--high',action='store_true',help='Require mode 2 for all matrices in this shard')
    args=cli.parse_args()
    if args.shard is None:
        with open(args.archive,'rb') as f:
            for name in index(f.fileno())[0]['shards']:print(name)
    else:
        sha=restore(args.archive,args.shard,sys.stdout.buffer,args.high)
        print(sha,args.shard,file=sys.stderr,flush=True)
