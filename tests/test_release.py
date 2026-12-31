"""Small CPU-only checks. CI requires no downloads of model parameters."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from codec import archive, decode, direct, inputs
from report import inspect

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT/'plan.json').read_bytes())


class Release(unittest.TestCase):
    def test_tensor_accounting(self):
        index = json.loads((ROOT/'codec/index.json').read_bytes())
        self.assertEqual(len(index), 434)
        count = 0
        pos = 0
        for item in sorted(index.values(), key=lambda i:i['offset']):
            self.assertEqual(item['offset'], pos)
            pos += (item['bytes']+7) & ~7
            count += int(np.prod(item['shape']))
        spec = PLAN['formats']['mix']
        self.assertEqual(count - 2152*2048, spec['unique'])
        self.assertEqual(pos+archive.HEADER, spec['bytes'])
        self.assertEqual(spec['bpw'], 8*spec['bytes']/spec['unique'])

    def test_immutable_protocol(self):
        self.assertEqual(PLAN, json.loads((ROOT/'engine/protocol.json').read_bytes()))
        self.assertEqual(sum(len(x) for x in PLAN['expected_tokens']), 202)
        self.assertEqual(len(PLAN['orders']),6)

    def test_shard_hash_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'data'
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                inputs._check(p,7,hashlib.sha256(b'correct').hexdigest())

    def test_header(self):
        doc = {'shards':{}, 'tensors':{}}
        data = archive.header(doc)
        self.assertEqual(len(data),archive.HEADER)
        self.assertEqual(data[:8],b'M4MIX005')
        self.assertEqual(json.loads(data[16:]),doc)

    def test_reject_bad_blocks(self):
        for fn in (decode.decode,decode.decode_phase,decode.decode_reg,decode.decode_cross,decode.unpack):
            with self.assertRaises(ValueError):
                fn(bytes(128))

    def test_aliases(self):
        w = np.arange(32*256,dtype='<u2').reshape(32,256)
        w[5] = w[3]
        w[31] = w[3]
        prefix,words = direct._vocabulary(w)
        self.assertEqual(len(words),30)
        self.assertEqual(prefix[:8],b'VOCAB032')
        np.testing.assert_array_equal(np.frombuffer(prefix,'<u4',2,40),[3,3])

    def test_direct_and_pair_roundtrip(self):
        sample = np.random.default_rng(42).standard_normal((12,2048)).astype('<f4')
        w = (sample.view('<u4')>>16).astype('<u2')
        w[0,:4] = [0,32768,1,32769]
        for mode,fn in [(4,decode.decode),(7,lambda data:decode.unpack(data[:-512])),(8,decode.decode_phase)]:
            with self.subTest(mode=mode):
                payload = direct.encode_direct(w,mode)
                self.assertEqual(fn(payload).tobytes(),w.tobytes())

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'keep'
            p.write_bytes(b'untouched')
            with self.assertRaises(FileExistsError):
                with inputs._publish(p,2,hashlib.sha256(b'ok').hexdigest()) as f:
                    f.write(b'ok')
            self.assertEqual(p.read_bytes(),b'untouched')

    def test_published_report(self):
        result = inspect(ROOT/'benchmarks/m4')
        self.assertEqual(len(result['rows']),6)
        self.assertEqual(result['device'],'Apple M4')

    def test_timing_tamper(self):
        base = ROOT/'benchmarks/m4'
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('plan','runs','summary'):
                (root/f'{name}.json').write_bytes((base/f'{name}.json').read_bytes())
            runs = root/'runs.json'
            data = json.loads(runs.read_bytes())
            data[1]['tokens_per_second'] *= 1.1
            runs.write_text(json.dumps(data))
            summary = root/'summary.json'
            meta = json.loads(summary.read_bytes())
            meta['runs'] = hashlib.sha256(runs.read_bytes()).hexdigest()
            summary.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Incorrect rate'):
                inspect(root)

    def test_decoders_and_shard_proofs(self):
        for mode, source in [('mix','decode.py'), ('q12','g12_decode.py')]:
            with self.subTest(mode=mode):
                info = json.loads((ROOT/'benchmarks/m4'/f'{mode}-proof.json').read_bytes())
                digest = hashlib.sha256((ROOT/'codec'/source).read_bytes()).hexdigest()
                self.assertEqual(info['source'], digest)
                self.assertEqual(info['archive'], PLAN['formats'][mode]['sha256'])
                self.assertEqual(info['shards'], {key:dict(meta,cmp=0) for key,meta in PLAN['shards'].items()})

    def test_published_engine_sources(self):
        data = json.loads((ROOT/'benchmarks/m4/plan.json').read_bytes())
        for key, value in PLAN.items():
            self.assertEqual(data[key], value)
        for name, digest in data['sources'].items():
            if not name.endswith('.dylib'):
                with self.subTest(name=name):
                    self.assertEqual(hashlib.sha256((ROOT/'engine'/name).read_bytes()).hexdigest(),digest)

    def test_decoding_table(self):
        from engine.text import Pieces, make_table, template
        spec = {'model':{'vocab':{'a':0, '\u0120':1, '\u00c2':2, '\u00a3':3, '\u010a':4}},
                'added_tokens':[{'id':5,'special':True,'content':'<stop>'},
                                {'id':6,'special':False,'content':'<ok>'}]}
        with tempfile.TemporaryFile() as f:
            make_table(spec,8,f)
            f.flush()
            table = Pieces(f)
            try:
                self.assertEqual(table.decode([0,1,2,3,4,5,6,7]),'a \u00a3\n<ok>')
                self.assertEqual(table.decode([2]),'\ufffd')
                self.assertEqual(table.decode([2,3]),'\u00a3')
            finally:
                table.close()
        self.assertEqual(template('test'),'<|im_start|>user\ntest<|im_end|>\n<|im_start|>assistant\n')

    @unittest.skipUnless((ROOT/'benchmarks/m4/chat.jsonl').is_file(), 'optional chat recording')
    def test_chat_log(self):
        from report import inspect_chat
        path = ROOT/'benchmarks/m4/chat.jsonl'
        med = inspect_chat(path)
        self.assertEqual(set(med),{'raw','mix','q12'})
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'bad.jsonl'
            rows = path.read_text().splitlines()
            first = json.loads(rows[0])
            first['stdout_sha256'] = '0'*64
            rows[0] = json.dumps(first)
            p.write_text('\n'.join(rows))
            with self.assertRaisesRegex(ValueError, 'responses differ'):
                inspect_chat(p)

    def test_demo_restarts_before_inference(self):
        from unittest.mock import patch
        import mix05
        question = '--one single prompt'
        calls = []
        def record(name):
            return lambda *a, **k: calls.append(name)
        with tempfile.TemporaryDirectory() as d:
            args = ['mix05','--model-dir',d,'demo','--tokens','16','--',question]
            with patch('sys.argv',args), patch('sys.stderr'), patch('codec.inputs.fetch',record('fetch')), \
                    patch('codec.archive.pack',record('pack')), patch('codec.archive.restore',record('verify')), \
                    patch('os.execv') as start:
                mix05.main()
            self.assertEqual(calls,['fetch','pack','verify'])
            cmd = start.call_args.args[1]
            self.assertEqual(cmd[-7:],['--model-dir',str(Path(d).resolve()),'chat','--tokens','16','--',question])
            with patch('sys.argv',cmd[2:]), patch.object(mix05,'build'), patch('engine.chat.chat') as chat:
                mix05.main()
            self.assertEqual(chat.call_args.args[2:],(question,16,'mix',False))

    def test_interactive_exclusion(self):
        from report import inspect_chat
        path = ROOT/'benchmarks/m4/interactive-excluded.jsonl'
        rows = [json.loads(row) for row in path.read_text().splitlines()]
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({r['stdout_sha256'] for r in rows}), 1)
        self.assertEqual([(r['round'],r['mode']) for r in rows if not r['resident']], [(2,'raw')])
        with self.assertRaisesRegex(ValueError, 'residency failed'):
            inspect_chat(path)

    def test_single_prompt_log(self):
        from report import inspect_chat
        root = ROOT/'benchmarks/m4'
        med = inspect_chat(root/'chat.jsonl')
        self.assertEqual(set(med),{'raw','mix','q12'})
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'bad.jsonl'
            rows = (root/'chat.jsonl').read_text().splitlines()
            first = json.loads(rows[0])
            first['resident_checks'][0] -= 16384
            rows[0] = json.dumps(first)
            p.write_text('\n'.join(rows))
            with self.assertRaisesRegex(ValueError, 'residency failed'):
                inspect_chat(p)
