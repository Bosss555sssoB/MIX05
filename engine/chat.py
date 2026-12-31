"""Small single-turn greedy chat. Each new question resets the context."""
import ctypes as ct
import json
import os
import sys
import time

from . import one as mix
from .text import prepare, template
from .control import one as control


def chat(folder, plan, prompt, tokens, mode, stats=False):
    runner = mix if mode == 'mix' else control
    for name in ('config','tokenizer'):
        if runner.sha(folder / (name+'.json')) != plan[name+'_sha256']:
            raise ValueError(f'Incorrect {name}.json for the pinned model revision')
    cfg = runner.read(folder/'config.json')
    if prompt is None:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(folder/'tokenizer.json'))
        capacity = 512
    else:
        if not prompt.strip():
            raise ValueError('Enter a nonempty prompt.')
        ids, tokenizer = prepare(folder/'tokenizer.json',prompt,cfg['vocab_size'])
        capacity = min(512,len(ids)+tokens)
    lib = runner.native()
    print(f"Loading {plan['model']} ({mode}) on Metal…", file=sys.stderr, flush=True)
    owners, table = runner.weights(folder, plan, cfg, mode, plan['formats'][mode])
    P, I = runner.P, runner.I
    lib.prepare_gpu.argtypes = [ct.c_char_p,P,P,I]
    lib.prepare_gpu.restype = I
    lib.gpu_report.restype = lib.gpu_done.restype = None
    ptrs = (P*len(owners))(*(runner.ptr(b) for b in owners))
    sizes = (ct.c_size_t*len(owners))(*(len(b) for b in owners))
    if lib.prepare_gpu((runner.D/'whole.metal').read_bytes(),ptrs,sizes,len(owners)):
        raise RuntimeError("No compatible Metal device")
    ctx = None
    try:
        ctx = lib.create_model(table,cfg['hidden_size'],cfg['intermediate_size'],
                               cfg['num_hidden_layers'],cfg['num_attention_heads'],
                               cfg['num_key_value_heads'],capacity,cfg['rms_norm_eps'],
                               cfg['rope_theta'],plan['splits'])
        if not ctx:
            raise RuntimeError("Unexpected tensor layout")
        buf = bytearray(cfg['vocab_size']*4)
        def step(tok, pos):
            top = lib.token_step(ctx,tok,pos,runner.ptr(buf))
            if not 0 <= top < cfg['vocab_size']:
                raise ValueError('Invalid model output')
            return top
        def resident():
            return sum(lib.present(runner.ptr(b),len(b)) for b in owners)
        # Touch every model page before decoding, as in the paired trials.
        stride = os.sysconf('SC_PAGE_SIZE')
        for b in owners:
            for i in range(0,len(b),stride):
                _ = b[i]
        while True:
            if prompt is None:
                question = input('\nQuestion (blank to exit) > ')
                if not question.strip():
                    return
                ids = tokenizer.encode(template(question),add_special_tokens=False).ids
                if len(ids) >= 512:
                    print("Shorten the question to fit 511 tokens including the template.",file=sys.stderr)
                    continue
            if stats:
                before = resident()
            start = time.monotonic()
            for pos, tok in enumerate(ids):
                top = step(tok,pos)
            first = time.monotonic()
            answer, shown = [], ''
            for j in range(min(tokens,512-len(ids))):
                if j:
                    top = step(top,len(ids)+j-1)
                if top in plan['eos']:
                    break
                answer.append(top)
                decoded = tokenizer.decode(answer).rstrip('\ufffd')
                if decoded.startswith(shown):
                    print(decoded[len(shown):],end='',flush=True)
                    shown = decoded
            elapsed = time.monotonic()-first
            print(flush=True)
            if stats:
                lib.gpu_report()
                # Count the final EOS step if sampled. The first token belongs to prefill.
                steps = j
                print(json.dumps(dict(mode=mode, model_bytes=sum(map(len,owners)),
                    resident_checks=[before,resident()], input_tokens=len(ids), output_tokens=len(answer),
                    first_seconds=first-start, decode_steps=steps, decode_seconds=elapsed,
                    tokens_per_second=steps/elapsed if steps and elapsed else None)),file=sys.stderr)
            print(f"{len(answer)} generated tokens · first token {first-start:.2f} s",file=sys.stderr)
            if prompt is not None:
                break
    finally:
        if ctx:
            lib.free_model(ctx)
        lib.gpu_done()
        if prompt is not None:
            tokenizer.close()
