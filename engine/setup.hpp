static void input_word(const Matrix& t,int id,float* dst){
    assert(t.mode==9 && t.width==2048);
    auto h=(const uint32_t*)t.data;
    const unsigned d=h[3],n=h[4];
    unsigned mask=h[8+2*(id/32)],bit=1u<<(id%32);
    unsigned rank=h[9+2*(id/32)]+__builtin_popcount(mask&(bit-1));
    unsigned r=mask&bit?h[8+h[2]/16+rank]:id-rank;
    const auto base=h+11656,book=base+8;
    const auto col=(const uint16_t*)(book+1024);
    const auto info=book+1024+d/2,offsets=info+n,body=offsets+(n+31)/32;
    const auto front=(const uint8_t*)body+r*d;
    const auto tail=body+n*d/4;
    unsigned pos=offsets[r>>5]+(info[r]&1048575);
    unsigned scale=base[6]+(info[r]>>20)+8;
    for(unsigned k=0;k<d;k++){
        unsigned j=(k&~127u)+((k>>2)&31)+(k&3)*32;
        unsigned pivot=(scale+col[j])&32752;
        unsigned v=front[k],cell=book[((pivot&112)<<3)+(v&127)],len=cell>>16;
        unsigned addr=pos>>5,shift=pos&31;pos+=len;
        unsigned extra=unsigned((uint64_t(tail[addr])+(uint64_t(tail[addr+1])<<32))>>shift)&((1u<<len)-1);
        dst[j]=bf(((cell+pivot+extra)&32767)|((v&128u)<<8));
    }
    assert(pos==(r+1==n?base[7]:offsets[(r+1)>>5]+(info[r+1]&1048575)));
}
