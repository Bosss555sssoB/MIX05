"""One-shot prompt encoding and byte-level streaming for the pinned tokenizer.

Build an anonymous, read-only decoding table before allocating weights. The full
tokenizer exits before model loading. Interactive chat keeps the stock tokenizer.
"""
from pathlib import Path
import json
import mmap
import struct
import subprocess
import sys
import tempfile


def template(question):
    return '<|im_start|>user\n'+question+'<|im_end|>\n<|im_start|>assistant\n'


def make_table(config, size, out):
    # The pinned ByteLevel alphabet lists visible bytes first, then escaped bytes.
    direct = [*range(33,127), *range(161,173), *range(174,256)]
    extras = sorted(set(range(256)).difference(direct))
    alphabet = {chr(i):i for i in direct}
    alphabet.update({chr(256+i):b for i,b in enumerate(extras)})
    pieces = [b''] * size
    for word, idx in config['model']['vocab'].items():
        pieces[idx] = bytes(alphabet[c] for c in word)
    for extra in config['added_tokens']:
        pieces[extra['id']] = b'' if extra['special'] else extra['content'].encode()
    offsets = [(size+1)*4]
    for piece in pieces:
        offsets.append(offsets[-1]+len(piece))
    out.write(struct.pack(f'<{len(offsets)}I',*offsets))
    out.writelines(pieces)


class Pieces:
    def __init__(self, source):
        self.table = mmap.mmap(source.fileno(),0,access=mmap.ACCESS_READ)

    def decode(self, ids):
        def read(token):
            a,b = struct.unpack_from('<II',self.table,token*4)
            return self.table[a:b]
        return b''.join(map(read,ids)).decode('utf-8','replace')

    def close(self):
        self.table.close()


def prepare(path, question, size):
    with tempfile.TemporaryFile() as temp:
        result = subprocess.run([sys.executable,'-I','-B',__file__,str(path),str(size),str(temp.fileno())],
                                pass_fds=(temp.fileno(),),input=template(question).encode('utf-8'),
                                stdout=subprocess.PIPE,check=True)
        return json.loads(result.stdout), Pieces(temp)


if __name__ == '__main__':
    from tokenizers import Tokenizer
    path = Path(sys.argv[1])
    tokenizer = Tokenizer.from_file(str(path))
    ids = tokenizer.encode(sys.stdin.buffer.read().decode('utf-8'),add_special_tokens=False).ids
    if len(ids) >= 512:
        sys.exit('Prompt exceeds 511 tokens including the template.')
    with open(int(sys.argv[3]),'wb') as out:
        make_table(json.loads(path.read_bytes()),int(sys.argv[2]),out)
    print(json.dumps(ids))
