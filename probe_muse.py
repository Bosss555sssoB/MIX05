"""Reproduce the two sampled Muse Glimmer BF16 weight checks from local shards."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from mix05_metal import PackedMatrix, _prepare
from portable import encode, decode

BASE = Path(__file__).resolve().parent
MODELS = ('Muse-Glimmer-30B', 'Muse-Glimmer-1.5-30B')


def shard_read(root, entry):
    name = entry['file']
    if Path(name).name != name or not name.endswith('.safetensors'):
        raise ValueError('Invalid shard name')
    with (root/name).open('rb') as f:
        f.seek(entry['offset'])
        return f.read(entry['length'])


def probe(model, reader, gpu=False):
    meta = json.loads((BASE/'benchmarks/muse'/f'{model}.json').read_bytes())
    totals = dict(samples=0, original_bytes=0, direct_packet_bytes=0,
                  portable_payload_bytes=0, fp32_values_checked=0)
    rng = np.random.default_rng(42)
    for record in meta['samples']:
        if record['length'] != 128*6656*2:
            raise ValueError('Unexpected sample length')
        data = reader(record)
        if len(data)!=record['length'] or hashlib.sha256(data).hexdigest()!=record['digest']:
            raise ValueError('Weight sample differs from the pinned revision')
        words = np.frombuffer(data,'<u2').reshape(128,6656)
        mode, payload = encode(data,True)
        if decode(mode,payload,len(data))!=data:
            raise ValueError('Portable decode mismatch')
        if gpu:
            with PackedMatrix(words) as packed, PackedMatrix(words,packed=False) as raw:
                for _ in range(4):
                    x = rng.standard_normal(6656).astype(np.float32)
                    ref, test = raw.matvec(x),packed.matvec(x)
                    if not np.all(np.isfinite(test)) or ref.tobytes()!=test.tobytes():
                        raise ValueError('FP32 output mismatch')
                    totals['fp32_values_checked'] += test.size
                length = packed.nbytes
        else:
            _, packet = _prepare(words,True)
            length = len(packet)
        totals['samples'] += 1
        totals['original_bytes'] += len(data)
        totals['portable_payload_bytes'] += len(payload)
        totals['direct_packet_bytes'] += length
    totals['direct_saving_percent'] = 100*(1-totals['direct_packet_bytes']/totals['original_bytes'])
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('folder',type=Path,help='directory of original safetensors shards')
    parser.add_argument('--metal',action='store_true',help='also compare four GPU products per sample')
    args = parser.parse_args()
    print(json.dumps(probe(args.model,lambda row:shard_read(args.folder,row),args.metal),indent=2))
