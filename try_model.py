"""Measure the optional PyTorch adapter on one local BF16 causal language model."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='local Transformers directory with safetensors, config and tokenizer')
    parser.add_argument('--prompt', default='Explain why the sky is blue in one sentence.')
    parser.add_argument('--steps',type=int,default=4,choices=range(1,33),metavar='N')
    parser.add_argument('--repeats',type=int,default=3,choices=range(1,11),metavar='N')
    args=parser.parse_args()
    if not args.folder.is_dir() or not any(p.is_file() for p in args.folder.glob('*.safetensors')):
        parser.error('Provide a local model directory containing .safetensors files.')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mix05_torch import compress_model
    torch.set_num_threads(min(4,torch.get_num_threads()))
    common=dict(local_files_only=True,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(args.folder,**common)
    model=AutoModelForCausalLM.from_pretrained(args.folder,use_safetensors=True,
                     dtype='auto',attn_implementation='eager',**common).eval()
    ids=tok(args.prompt,return_tensors='pt').input_ids
    if not 0 < ids.shape[1] <= 256:
        parser.error('Use a prompt of 1 to 256 tokens.')
    def tensors():
        storage={}
        for t in (*model.parameters(), *model.buffers()):
            block=t.untyped_storage()
            storage[(t.device,block.data_ptr())]=block.nbytes()
        return sum(storage.values())

    @torch.inference_mode()
    def trial():
        tokens=ids
        scores=[]
        for _ in range(args.steps):
            values=model(input_ids=tokens,use_cache=False).logits[:,-1,:].contiguous().clone()
            scores.append(values.view(torch.uint8))
            tokens=torch.cat([tokens,values.argmax(dim=-1,keepdim=True)],dim=-1)
        return torch.cat(scores)
    def check_run(reference):
        samples=[]
        for _ in range(args.repeats):
            start=time.perf_counter()
            out=trial()
            samples.append(time.perf_counter()-start)
            if not torch.equal(reference,out):
                raise ValueError('Different next-token logit bytes. Reload the original model.')
        return statistics.median(samples)
    original=tensors()
    reference=trial()
    baseline=check_run(reference)
    model,report=compress_model(model)
    if not report['packed_layers']:
        parser.error('No eligible BF16 linear layers. Check dtype, sharing, hooks and architecture.')
    packed=tensors()
    if not torch.equal(reference,trial()):
        raise ValueError('Packed output differs. Reload the original model.')
    elapsed=check_run(reference)
    print(json.dumps(dict(decoder=report["decoder"],packed_layers=report['packed_layers'],skipped_layers=len(report['skipped']),
          original_tensor_bytes=original,packed_tensor_bytes=packed,
          tensor_storage_reduction_percent=round(100*(1-packed/original),4),
          next_token_logit_bytes_matched=reference.numel(),steps=args.steps,repeats=args.repeats,
          raw_seconds=baseline,packed_seconds=elapsed),indent=2))

if __name__=='__main__':
    main()
