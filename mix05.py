#!/usr/bin/env python3
"""Lossless Qwen2.5-3B-Instruct on Apple Silicon. Only fetch and demo access the network."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
BASE = Path(__file__).resolve().parent
ENGINE = BASE/'engine'
DATA = BASE/'models'
PLAN = json.loads((BASE/'plan.json').read_bytes())


def build(force=False):
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise RuntimeError('Use native ARM64 Python on an Apple Silicon Mac.')
    for d in (ENGINE, ENGINE/'control'):
        library = d/'whole.dylib'
        sources = [d/'whole.mm', ENGINE/'meter.hpp', *d.glob('*.hpp')]
        if not force and library.exists() and all(p.stat().st_mtime_ns <= library.stat().st_mtime_ns for p in sources):
            continue
        print(f"Building {d.relative_to(BASE)}…",file=sys.stderr,flush=True)
        with tempfile.TemporaryDirectory(dir=d) as tmp:
            out = Path(tmp)/library.name
            subprocess.run(['clang++','-std=c++17','-O3','-mcpu=native','-ffp-contract=off',
                            '-fno-fast-math','-fPIC','-fobjc-arc','-dynamiclib','whole.mm',
                            '-framework','Foundation','-framework','Metal','-install_name','whole.dylib','-o',out],cwd=d,check=True)
            out.replace(library)


def main():
    if not __debug__ or sys.version_info < (3,12):
        raise RuntimeError('Use Python 3.12 without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,default=DATA,help='folder containing model files (default ./models)')
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('build',help='compile the Metal hosts from source')
    sub.add_parser('doctor',help='show hardware, dependencies, free disk and model paths')
    for name, usage in [('demo','download, compress, verify and chat'), ('chat','generate with an existing model')]:
        p = sub.add_parser(name,help=usage)
        p.add_argument('prompt',nargs='?',help='one question, or omit to enter interactive mode')
        p.add_argument('--tokens',default=128,type=int,help='maximum answer length (1–480)')
        if name == 'chat':
            p.add_argument('--stats',action='store_true',help='show per-question performance and process memory in JSON on stderr')
            p.add_argument('--format',choices=['mix','q12','raw'],default='mix')
    sub.add_parser('fetch',help='download the four pinned files from Hugging Face')
    sub.add_parser('pack',help='compress original files locally into mix05.bfl')
    sub.add_parser('pack-reference',help='build the optional 12-bit benchmark archive with exact exceptions')
    p = sub.add_parser('verify',help='restore both shards one at a time and compare every byte')
    p.add_argument('--format',choices=['mix','q12'],default='mix')
    sub.add_parser('restore',help='write the exact two original shards').add_argument('destination',type=Path)
    p = sub.add_parser('benchmark',help='six complete triplets with residency, timing and FP32 checks')
    p.add_argument('--out',type=Path,default=BASE/'runs'/'local')
    p = sub.add_parser('report',help='audit a saved benchmark without downloading or running a model')
    p.add_argument('directory',type=Path,nargs='?',default=BASE/'benchmarks'/'m4')
    args = parser.parse_args()
    action = args.command
    root = args.model_dir.expanduser().resolve()
    if hasattr(args,'tokens') and not 1 <= args.tokens <= 480:
        parser.error('Choose an answer length from 1 to 480')
    if action == 'report':
        from report import report
        return report(args.directory)
    if action == 'doctor':
        import importlib.metadata as md
        print(platform.platform(), platform.machine(), 'Python',platform.python_version())
        print('Model folder',root)
        print('Free space', round(shutil.disk_usage(next(x for x in (root,*root.parents) if x.exists())).free / 1e9,1),'GB')
        print('Compiler',shutil.which('clang++') or 'not found')
        for package in ('numpy','tokenizers'):
            try:
                print(package,md.version(package))
            except md.PackageNotFoundError:
                print(package,'missing')
        for f in [*PLAN['shards'],'config.json','tokenizer.json','mix05.bfl','q12.bfl']:
            print(f,(root/f).stat().st_size if (root/f).is_file() else 'missing')
        return
    if action == 'build':
        return build(True)
    if action in ('fetch','demo'):
        from codec.inputs import fetch
        print('Weights are under the Qwen Research License. See the README.', file=sys.stderr)
        fetch(root)
    if action in ('pack','verify','restore','demo'):
        from codec.archive import pack, restore
        if action in ('pack','demo'):
            pack(root)
        if action in ('verify','demo'):
            restore(root,mode=getattr(args,'format','mix'))
        if action == 'restore':
            restore(root,args.destination)
    if action == 'pack-reference':
        from codec.inputs import encode_g12
        print('Benchmark archive verified',encode_g12(root))
    if action == 'demo':
        # Drop encoder dependencies and scratch memory before loading the model.
        cmd = [sys.executable,'-B',str(BASE/'mix05.py'),'--model-dir',str(root),
               'chat','--tokens',str(args.tokens)]
        if args.prompt is not None:
            cmd.extend(['--',args.prompt])
        os.execv(sys.executable,cmd)
    if action == 'chat':
        build()
        from engine.chat import chat
        return chat(root, PLAN, args.prompt, args.tokens, getattr(args,'format','mix'), getattr(args,'stats',False))
    if action == 'benchmark':
        from engine.trials import main as trials
        from report import report
        if json.loads((ENGINE/'protocol.json').read_bytes()) != PLAN:
            raise ValueError('Inconsistent benchmark protocol')
        for f in [*PLAN['shards'],'mix05.bfl','q12.bfl','config.json']:
            if not (root/f).is_file():
                raise FileNotFoundError(f'Missing {f}. Run fetch, pack and pack-reference first.')
        build()
        trials(root,args.out.resolve())
        report(args.out)


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        print('Stopped.',file=sys.stderr)
        sys.exit(130)
    except (OSError,ValueError,RuntimeError,ImportError,subprocess.CalledProcessError) as e:
        sys.exit(f'MIX05: {e}')
