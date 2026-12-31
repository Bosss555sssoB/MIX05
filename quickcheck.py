"""Offline demo of portable compression. Requires NumPy and no model download."""
from pathlib import Path
import hashlib
import json
import tempfile
import numpy as np
from portable import pack, unpack


def main():
    shape = [1024, 1024]
    # Generate a fixture, then treat the resulting BF16 words as immutable.
    rng = np.random.default_rng(42)
    f = rng.standard_normal(shape,dtype=np.float32)
    words = (f.view(np.uint32) >> 16).astype('<u2')
    words[0,:4] = [0x0000,0x8000,0x0001,0x7FC1]
    meta = {'projection.weight':dict(shape=shape,dtype='BF16',data_offsets=[0,words.nbytes])}
    header = json.dumps(meta,separators=(',',':')).encode()
    header += b' '*(-len(header)%8)
    with tempfile.TemporaryDirectory() as d:
        src,arc,dst = [Path(d)/n for n in ('example.safetensors','weights.stbf','copy.safetensors')]
        src.write_bytes(len(header).to_bytes(8,'little')+header+words.tobytes())
        result = pack(src,arc)
        unpack(arc,dst)
        a,b = src.read_bytes(),dst.read_bytes()
        if a!=b:
            raise RuntimeError('Byte comparison failed')
        print('Portable storage demo with synthetic BF16 data')
        print(f"Original    {len(a):,} bytes")
        print(f"Archive     {result['archive_bytes']:,} bytes")
        print('Restored    every byte matched')
        print('SHA-256    ',hashlib.sha256(b).hexdigest())
        print('Try your own file with python3 portable.py pack model.safetensors model.stbf')


if __name__ == '__main__':
    main()
