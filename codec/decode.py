"""Decode a local M4MIX005 archive. CPython 3, NumPy. No original files or encoder required."""
from pathlib import Path
import sys,hashlib,json,base64
"""Decode the BF8DIR07 8-bit-address format without the source or encoder."""
import numpy as np,struct
def decode(blob):
    name,h,d,idxbits,words,_,_=struct.unpack_from('<8s6I',blob)
    if name!=b'BF8DIR07' or not h or d%256 or idxbits!=7 or not d:raise ValueError('header')
    p=32
    def take(n,kind='<u4'):
        nonlocal p
        a=np.frombuffer(blob,kind,n,p)
        p+=a.nbytes
        return a
    book=take(128)
    col=take(d,'<u2').astype('i4')
    row=take(2*h).reshape(h,2)
    lo=take(h*d//4).reshape(h,-1)
    tail=take(words+2)
    if p!=len(blob) or row[0,1] or any(tail[-2:]):raise ValueError('offset')
    if not np.all((book>>16)<=15):raise ValueError('width')
    out=np.empty((h,d),'<u2')
    end=np.r_[row[1:,1],words]
    for i in range(0,h,128):
        s=slice(i,i+128);n=len(lo[s])
        z=((lo[s,:,None]>>np.array([0,8,16,24]))&255).reshape(n,d)
        keys=z&127
        entry=book[keys]
        length=entry>>16
        at=length.cumsum(1,dtype='i8')
        assert np.all(row[s,1]+((at[:,-1]+31)//32)==end[s])
        start=at-length
        loc=row[s,1,None]+(start>>5)
        window=tail[loc].astype('u8')+(tail[loc+1].astype('u8')<<32)
        extra=((window>>(start&31).astype('u8')).astype('u4'))&((1<<length)-1)
        v=((entry&32767)+extra).reshape(n,-1,32,4).transpose(0,1,3,2).reshape(n,d)
        sign=((z&128)<<8).reshape(n,-1,32,4).transpose(0,1,3,2).reshape(n,d)
        out[s]=sign|((v+row[s,0,None]+col)&32767)
    return out

"""PAIRX064 reference reader. No encoder, source, or side data required."""
import struct
import numpy as np

def unpack(packet):
    magic,h,d=struct.unpack_from('<8sII',packet)
    if magic!=b'PAIRX064' or h%4 or d%128: raise ValueError('header')
    words=np.frombuffer(packet,'<u4',64,16)
    c=np.frombuffer(packet,'<i2',d,272).astype('i4')
    meta=np.frombuffer(packet,'<u4',2*h,272+2*d).reshape(h,2)
    fixed=272+2*d+8*h
    base=fixed+5*h*d//4
    tail=np.frombuffer(packet,'<u4',offset=base)
    assert np.all(tail[-2:]==0) and meta[0,1]==0
    out=np.empty((h,d),'<u2')
    for s in range(0,h,128):
        r=min(128,h-s)
        # 32 consecutive lanes, two adjacent pairs per lane.
        start=fixed+s*5*d//4
        low=np.frombuffer(packet,'<u4',r*d//4,start).reshape(r,-1)
        rest=np.frombuffer(packet,'u1',r*d//4,start+r*d).reshape(r,-1).astype('u4')
        tags=(low>>28)|(rest<<4)
        pair=np.stack((tags&63,tags>>6),axis=2).reshape(r,-1)
        params=words[pair]
        k=(params>>18)&15
        l=params>>22
        sz=k+l
        end=sz.cumsum(axis=1,dtype='i8')
        off=end-sz
        expected=np.r_[meta[1:,1],len(tail)-2][s:s+r]
        assert np.all(meta[s:s+r,1]+((end[:,-1]+31)//32)==expected)
        bit=off&31
        ptr=(off>>5)+meta[s:s+r,1,None]
        chunk=(tail[ptr]>>bit)|(tail[ptr+1]<<(32-bit))
        h0=(params&511)+(chunk&((1<<k)-1))
        h1=((params>>9)&511)+((chunk>>k)&((1<<l)-1))
        hi=np.stack((h0,h1),axis=2).reshape(r,-1,32,4).transpose(0,1,3,2).reshape(r,d)
        v=(low[:,:,None]>>np.array([0,7,14,21]))&127
        v=v.reshape(r,-1,32,4).transpose(0,1,3,2).reshape(r,d)
        hi=(hi+meta[s:s+r,:1]+c)&511
        out[s:s+r]=(hi<<6)|(v&63)|((v&64)<<9)
    return out


"""Decode an isolated PHASE008 block with no encoder, reference or auxiliary data."""
import struct,numpy as np
def decode_phase(blob):
    name,h,d,k,words,minimum,bits=struct.unpack_from('<8s6I',blob)
    if name!=b'PHASE008' or not h or d not in (2048,11008) or k!=7 or (bits+31)//32!=words:raise ValueError('header')
    p=32
    def take(n,kind='<u4'):
        nonlocal p
        a=np.frombuffer(blob,kind,n,p)
        p+=a.nbytes
        return a
    book=take(1024)
    if np.any((book>>16)>15):raise ValueError('width')
    col=take(d,'<u2').astype('i4')
    row=take(h)
    group=32 if d==2048 else 4
    starts=take((h+group-1)//group)
    addr=(row&1048575)+starts[np.arange(h)//group]
    lo=take(h*d//4).reshape(h,-1)
    tail=take(words+2)
    if p!=len(blob) or addr[0] or tail[-2:].any():raise ValueError('offset')
    out=np.empty((h,d),'<u2')
    end=np.r_[addr[1:],bits]
    for i in range(0,h,128):
        s=slice(i,i+128);n=len(lo[s])
        anchor=((row[s,None]>>20)+minimum+col+8)&32752
        seq=anchor.reshape(n,-1,4,32).transpose(0,1,3,2).reshape(n,d)
        z=((lo[s,:,None]>>np.array([0,8,16,24]))&255).reshape(n,d)
        entry=book[((seq&112)<<3)+(z&127)]
        length=entry>>16
        at=length.cumsum(1,dtype='i8')+addr[s,None]
        if not np.all(at[:,-1]==end[s]):raise ValueError('row')
        start=at-length
        loc=start>>5
        window=tail[loc].astype('u8')+(tail[loc+1].astype('u8')<<32)
        extra=((window>>(start&31).astype('u8')).astype('u4'))&((1<<length)-1)
        v=(((z&128)<<8)|((seq+entry+extra)&32767))
        out[s]=v.reshape(n,-1,32,4).transpose(0,1,3,2).reshape(n,d)
    return out

"""Standalone Cross16 reader. Only the packet, CPython and NumPy required."""
from pathlib import Path
import numpy as np,sys,hashlib,struct
def decode_cross(blob):
    name,d,h,n,slow,bits,words,sh=struct.unpack_from('<8s6I32s',blob)
    if name!=b'CROSS016' or (h,d)!=(11008,2048) or not 0<n<h:raise ValueError('header')
    p=64
    def take(kind,count):
        nonlocal p
        a=np.frombuffer(blob,kind,count,p)
        p+=a.nbytes
        return a
    book=take('<u4',256).reshape(16,16);which=take('<u2',h);param=take('<u4',h)
    panels=take('<u2',h//8)
    sel=(which&32768)!=0
    assert np.array_equal(which[sel]-32768,np.arange(n)) and np.array_equal(which[~sel],np.arange(h-n))
    assert int(np.sum(panels>>15))==slow and np.array_equal(panels&32767,np.r_[0,np.cumsum(sel)[:-1]][::8])
    other=take('<u4',128);cols=take('<u2',d)
    basis=take('<f2',64*d).reshape(64,d).astype('f8')
    packed=take('u1',n*96).reshape(n,4,8,3).astype('i4')
    vals=np.stack((packed[:,:,:,0]+(packed[:,:,:,1]%16)*256,packed[:,:,:,1]//16+packed[:,:,:,2]*16),axis=3)
    coeff=np.where(vals>2047,vals-4096,vals).transpose(0,2,1,3).reshape(n,64)
    offsets=take('<u4',512)
    data=take('u1',(2*h-n)*d//2).reshape(d//16,-1)
    stream=take('<u4',words+2)
    if p!=len(blob) or stream[-2:].any() or offsets[0] or np.any(offsets[1:]<offsets[:-1]):raise ValueError('length')
    lengths=np.empty((h,d),'u1')
    start=np.empty((h,d),'<u2')
    mask=np.empty((h,d),'<u2')
    pointer=0
    for i in range(0,h,128):
        r=slice(i,i+128);count=len(sel[r])
        tags=np.empty((count,d),'u1')
        for j in range(count):
            if sel[i+j]:
                t=data[:,pointer:pointer+8].ravel()
                tags[j,0::2]=t%16;tags[j,1::2]=t//16
                pointer+=8
            else:
                tags[j]=data[:,pointer:pointer+16].ravel()
                pointer+=16
        selected=sel[r];s=np.flatnonzero(selected)
        if len(s):
            a=coeff[which[i+s]-32768]
            dots=a.astype('f8')@basis
            ex=(param[i+s,None]>>16).astype('u1').view('i1')
            v=np.ldexp(dots.astype('f4'),ex).view('u4')
            pred=(v>>16)+((v&65535)>32768)+(((v&65535)==32768)&((v>>16)&1))
            mag=(pred&32767).astype('i4');sd=(param[i+s,None]&65535).astype('i4')
            group=np.clip((mag-sd)//64+5,0,15)
            item=book[group,tags[s]]
            lengths[i+s]=item>>16;start[i+s]=(item+np.maximum(mag,sd))&65535;mask[i+s]=pred&32768
        s=np.flatnonzero(~selected)
        if len(s):
            item=other[tags[s]&127]
            lengths[i+s]=item>>16;start[i+s]=(item+param[i+s,None]+cols)&32767;mask[i+s]=(tags[s].astype('u2')&128)<<8
    assert pointer==data.shape[1] and lengths.max()<=16 and int(lengths.sum())==bits
    # Invert the physical assignment from 32 lanes into each 8-by-8 fragment.
    ordering=np.array([8*((j//2)%4+4*(j//16))+2*(j%2)+4*((j//8)%2)+k for j in range(32) for k in [0,1]])
    reverse=np.argsort(ordering)
    lens=lengths.reshape(344,4,8,128,2,8).transpose(3,1,0,4,2,5).reshape(512,344,2,64)
    endaddr=np.r_[offsets[1:],words]
    extra=np.empty_like(lens,dtype='<u2')
    for s in range(0,512,16):
        ix=slice(s,s+16)
        l=lens[ix][:,:,:,ordering].reshape(16,-1)
        end=l.cumsum(1,dtype='i8')
        assert np.array_equal(offsets[ix]+((end[:,-1]+31)//32),endaddr[ix])
        at=end-l
        addr=offsets[ix,None]+at//32
        window=stream[addr].astype('u8')+(stream[addr+1].astype('u8')<<32)
        suffix=(window>>(at%32).astype('u8')).astype('u4')&((1<<l.astype('i4'))-1)
        extra[ix]=suffix.reshape(16,344,2,64)[:,:,:,reverse]
    delta=extra.reshape(128,4,344,2,8,8).transpose(2,1,4,0,3,5).reshape(h,d)
    word=start+delta
    word[~sel]&=32767
    output=np.ascontiguousarray((word^mask).T,dtype='<u2')
    if hashlib.sha256(output).digest()!=sh:raise ValueError('decoded checksum')
    return output

def decode_reg(blob):
    name,h,d,n,k,first,nwords,digest=struct.unpack_from('<8s6I32s',blob)
    if name!=b'MMAREG12' or (h,d)!=(11008,2048) or n>=h:raise ValueError('header')
    m=(n+7)&~7
    ptr=64
    def take(kind,size):
        nonlocal ptr
        value=np.frombuffer(blob,kind,size,ptr)
        ptr+=value.nbytes
        return value
    table=take('<u4',256).reshape(16,16)
    where=take('<u2',h)
    assert np.array_equal(np.sort(where),np.arange(h))
    basis=take('<f2',64*d).reshape(64,d).astype('f8')
    data=take('<u4',m*24).reshape(-1,6,32).transpose(0,2,1).copy().view('u1').reshape(-1,32,8,3).astype('i4')
    pairs=np.stack((data[:,:,:,0]+(data[:,:,:,1]%16)*256,data[:,:,:,1]//16+data[:,:,:,2]*16),axis=3)
    pairs=np.where(pairs>2047,pairs-4096,pairs)
    lane=np.arange(32)
    pos=8*((lane//2)%4+4*(lane//16))+2*(lane%2)+4*((lane//8)%2)
    order=np.argsort(np.stack((pos,pos+1),axis=1).ravel())
    a=pairs.transpose(0,2,1,3).reshape(-1,8,64)[:,:,order].reshape(-1,8,8,8).transpose(0,2,1,3).reshape(m,64)
    params=take('<u4',m)
    offsets=take('<u4',m//8)
    tags=take('<u4',m*d//8).reshape(m//8,64,32)
    tail=take('<u4',nwords+2)
    assert (ptr+7)//8==first//2 and not tail[-2:].any()
    out=np.empty((h,d),'<u2')
    end=np.r_[offsets[1:],nwords]
    for i in range(0,m,256):
        s=slice(i,i+256);g=slice(i//8,i//8+32)
        scale=(params[s,None]>>16).astype('u1').view('i1')
        v=np.ldexp((a[s].astype('f8')@basis).astype('f4'),scale).view('u4')
        z=(v+32767+((v>>16)&1))>>16
        mag=(z&32767).astype('i4');sd=(params[s,None]&65535).astype('i4')
        group=np.clip((mag-sd)//64+5,0,15)
        def ordinary(seq):
            return seq.reshape(-1,64,4,64)[:,:,:,order].reshape(-1,64,4,8,8).transpose(0,3,1,2,4).reshape(-1,d)
        codes=(tags[g,:,:,None]>>(4*np.arange(8,dtype='u4')))&15
        codes=codes.reshape(-1,64,32,4,2).transpose(0,1,3,2,4)
        entry=table[group,ordinary(codes)]
        width=(entry>>16).reshape(-1,8,64,4,8).transpose(0,2,3,1,4).reshape(-1,64,4,64)[:,:,:,np.argsort(order)].reshape(len(tags[g]),-1)
        p=width.cumsum(1,dtype='i8')
        assert np.array_equal(offsets[g]+(p[:,-1]+31)//32,end[g])
        at=p-width;loc=offsets[g,None]+at//32
        bits=(tail[loc].astype('u8')+(tail[loc+1].astype('u8')<<32))>>(at%32).astype('u8')
        extra=ordinary(bits.astype('u4')&((1<<width)-1))
        w=((entry+extra+np.maximum(mag,sd))&65535)^(z&32768)
        keep=min(len(w),n-i)
        out[where[i:i+keep]]=w[:keep]
    out[where[n:]]=decode(blob[4*first:])
    if hashlib.sha256(out).digest()!=digest:raise ValueError('Reg12 SHA')
    return out

def restore(data,sink):
    ident,h,w,n,dup=struct.unpack_from('<8sIIII',data)
    if ident!=b'VOCAB032' or n+dup!=h or h!=151936 or w!=2048:raise ValueError('bad header')
    base=32+h//4
    first=(base+4*dup+7)&~7
    mask=np.frombuffer(data,'<u4',h//16,32).reshape(-1,2)
    where=np.frombuffer(data,'<u4',dup,base)
    values=decode_phase(memoryview(data)[first:])
    if values.shape!=(n,w):raise ValueError('bad inner shape')
    r=t=0
    for i,(tag,index) in enumerate(mask):
        if i%128==0 and Path('STOP').exists():raise SystemExit('stop')
        if index!=t:raise ValueError('bad alias rank')
        if not tag:
            sink.write(values[r:r+32].tobytes());r+=32
            continue
        for bit in range(32):
            if (int(tag)>>bit)&1:
                if t>=dup or where[t]>=r:raise ValueError('alias ahead')
                sink.write(values[where[t]].tobytes());t+=1
            else:
                sink.write(values[r].tobytes());r+=1
    if r!=n or t!=dup:raise ValueError('count')


def reconstruct(path,name,sink):
    if not __debug__ or sys.byteorder!='little':raise RuntimeError('requires checks and little endian')
    if name not in ('model-00001-of-00002.safetensors','model-00002-of-00002.safetensors'):raise ValueError(name)
    with path.open('rb') as f:
        ident,total=struct.unpack('<8sQ',f.read(16))
        if ident!=b'M4MIX005' or total!=229376-16:raise ValueError('M4MIX005 header')
        ix=json.loads(f.read(total))
        hdr=base64.b64decode(ix['shards'][name],validate=True)
        if int.from_bytes(hdr[:8],'little')+8!=len(hdr):raise ValueError('source header')
        h=json.loads(hdr[8:]);h.pop('__metadata__',None)
        sink.write(hdr)
        prev=0
        for key,v in sorted(h.items(),key=lambda z:z[1]['data_offsets'][0]):
            if Path('STOP').exists():raise SystemExit('stop')
            a,b=v['data_offsets']
            item=ix['tensors'][key]
            assert a==prev and b>a and item['shape']==v['shape'] and v['dtype']=='BF16'
            prev=b
            f.seek(16+total+item['offset'])
            assert 0<item['bytes']<650000000
            blob=f.read(item['bytes'])
            assert len(blob)==item['bytes']
            mode=item['mode']
            if mode==9:
                assert v['shape']==[151936,2048] and b-a==622329856
                restore(blob,sink)
                del blob
                continue
            if mode==0:raw=blob
            elif mode==4:raw=decode(blob).tobytes()
            elif mode==8:raw=decode_phase(blob).tobytes()
            elif mode==10:raw=decode_reg(blob).tobytes()
            elif mode==11:raw=decode_cross(blob).tobytes()
            elif mode==7:raw=unpack(blob[:-512]).tobytes()
            else:raise ValueError('unknown codec')
            if len(raw)!=b-a:raise ValueError('length')
            sink.write(raw)
            del blob,raw
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('python3 -I -B decode.py mix05.bfl model-00001-of-00002.safetensors > destination')
    reconstruct(Path(sys.argv[1]),sys.argv[2],sys.stdout.buffer)
