"""Direct BF16 packet encoder for MIX05. No checkpoint-specific file inputs."""

import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from .direct_pair import encode_pair


@lru_cache(maxsize=1)
def build():
    """Compile and load the integer anchor optimizer once per process."""
    source = Path(__file__).with_name("direct_refine.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp) / "direct_refine.dylib"
        flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        subprocess.run(["clang++", "-O3", "-std=c++17", *flags, str(source),
                        "-o", str(library)], check=True)
        return ct.CDLL(str(library))


def _validate(w):
    if not __debug__:
        raise RuntimeError("Run without -O so that packet checks remain enabled.")
    if sys.byteorder != "little":
        raise RuntimeError("MIX05 packing requires a little-endian host.")
    if not isinstance(w, np.ndarray) or w.ndim != 2 or w.dtype != np.dtype("<u2"):
        raise TypeError("Expected a 2-D uint16 array of BF16 bit patterns.")
    if not w.flags.c_contiguous or not w.size or w.shape[1] % 128:
        raise ValueError("Expected contiguous nonempty rows in multiples of 128 columns.")


def fp(w):
    return (w.astype("u4") << 16).view("f4")


def center(w, axis):
    sigma = np.sqrt((fp(w) ** 2).mean(axis=axis))
    return np.clip(np.rint(128 * np.log2(np.maximum(2.0 ** (-100), sigma))), -30000, 30000).astype('i4')


def anchors(w, *, chunked=False):
    """Estimate row scales and shrink column corrections toward zero."""
    (h, d) = w.shape
    if chunked:
        rows = np.concatenate([center(w[i:i + 128], 1) for i in range(0, h, 128)])
    else:
        rows = center(w, 1)
    rms = np.exp2(rows.astype('f4') / 128)
    sums = np.zeros(d, 'f8')
    for s in range(0, h, 128):
        y = fp(w[s:s + 128]) / rms[s:s + 128, None]
        sums += (y * y).sum(0, dtype='f8')
    col = np.rint(64 * np.log2((sums + 32) / (h + 32))).clip(-4096, 4096).astype('i4')
    return (rows + 127 * 128, col)


def hist(w, row, col):
    hist = np.zeros(32768, 'i8')
    for s in range(0, len(row), 256):
        v = (w[s:s + 256] & 32767).astype('i4') - row[s:s + 256, None] - col + 16384 & 32767
        hist += np.bincount(v.ravel(), minlength=32768)
    return hist


def plan(cnt):
    """Pick 127 non-overlapping dyadic intervals by dynamic programming. Tag 127 escapes."""
    origin = 16384 - 3072
    ss = np.r_[0, cnt[origin:origin + 4096].cumsum()]
    g = np.zeros(len(ss), 'i8')
    prev = []
    for t in range(127):
        m = np.zeros(len(ss), 'i8')
        back = np.full(len(ss), -1, 'i1')
        for k in range(13):
            width = 1 << k
            candidate = g[:-width] + (15 - k) * (ss[width:] - ss[:-width])
            mask = candidate > m[width:]
            m[width:][mask] = candidate[mask]
            back[width:][mask] = k
        g = np.maximum.accumulate(m)
        which = np.maximum.accumulate(np.where(m == g, np.arange(len(g)), 0))
        prev.append((which, back))
    end = len(g) - 1
    table = []
    for (which, back) in prev[::-1]:
        j = int(which[end])
        k = int(back[j])
        if k < 0:
            break
        end = j - (1 << k)
        table.append((int(end - 3072), k))
    return (table[::-1] + [(0, 15)] * (128 - len(table)), int(15 * int(cnt.sum()) - g[-1]))


def encode_g8(w):
    """Emit one BF8DIR07 block, including the two trailing guard words."""
    _validate(w)
    (rows, col) = anchors(w)
    (h, d) = w.shape
    (table, pred) = plan(hist(w, rows, col))
    a = np.full(32768, 127, 'u1')
    for (j, (left, k)) in enumerate(table):
        if k < 15:
            addr = np.arange(left, left + (1 << k)) & 32767
            assert np.all(a[addr] == 127)
            a[addr] = j
    widths = np.array([k for (_, k) in table], '<u4')
    base = np.array([l & 32767 for (l, _) in table], '<u4')
    book = base | (widths << 16)
    offsets = np.empty((h, 2), '<u4')
    offsets[:, 0] = rows & 32767
    lo = bytearray()
    tail = bytearray()
    bits = 0
    for i in range(0, h, 128):
        s = slice(i, i + 128)
        n = len(w[s])
        z = (w[s] & 32767).astype('i4') - rows[s, None] - col & 32767
        flags = a[z]
        low = (flags | ((w[s] >> 8) & 128)).astype('u1')
        lo += low.reshape(n, -1, 4, 32).transpose(0, 1, 3, 2).tobytes()
        raw = (z - base[flags] & 32767).astype('u4').reshape(n, -1, 4, 32).transpose(0, 1, 3, 2).reshape(n, d)
        length = widths[flags].reshape(n, -1, 4, 32).transpose(0, 1, 3, 2).reshape(n, d)
        assert np.all(raw < 1 << length)
        end = length.cumsum(1, dtype='i8')
        bits += int(end[:, -1].sum())
        nw = (end[:, -1] + 31) // 32
        first = nw.cumsum() - nw
        offsets[s, 1] = len(tail) // 4 + first
        start = end - length
        loc = first[:, None] + (start >> 5)
        chunk = raw.astype('u8') << (start & 31).astype('u8')
        buf = np.zeros(int(nw.sum() + 2), '<u4')
        np.bitwise_or.at(buf, loc, chunk.astype('u4'))
        np.bitwise_or.at(buf, loc + 1, (chunk >> 32).astype('u4'))
        tail += buf[:-2].tobytes()
    assert pred == bits
    header = struct.pack('<8s6I', b'BF8DIR07', h, d, 7, len(tail) // 4, 0, 0) + book.tobytes() + (col & 32767).astype('<u2').tobytes() + offsets.tobytes()
    data = header + lo + tail + bytes(8)
    return data


def geometry(h, d):
    group = 32 if d == 2048 else 4
    assert 15 * d * group < 2 ** 20
    return group


def classes(r, c, p):
    step = 128 // p
    a = (r[:, None] + c + step // 2) & -step
    return (a, (a & 127) // step)


def measure(w, r, c, p):
    (h, d) = w.shape
    assert int(r.max() - r.min()) < 4096
    groups = geometry(h, d)
    freq = np.zeros(p * 32768, 'i8')
    for s in range(0, h, 128):
        (a, k) = classes(r[s:s + 128], c, p)
        v = (w[s:s + 128].astype('i4') - a + 16384 & 32767) + (k << 15)
        freq += np.bincount(v.ravel(), minlength=len(freq))
    cost = 0
    books = []
    for cnt in freq.reshape(p, 32768):
        (table, length) = plan(cnt)
        cost += length
        books.append(table)
    meta = 32 + p * 512 + 2 * d + 4 * h + 4 * ((h + groups - 1) // groups) + 8
    return dict(p=p, bits=cost, metadata=meta, side=4 * ((cost + 31) // 32), packet=w.size + meta + 4 * ((cost + 31) // 32), books=books)


def symbols(books):
    assert len(books) == 8
    lookup = np.full((8, 32768), 127, 'u1')
    spans = np.array(books, dtype='i4')
    counts = spans[:, :, 1]
    bases = spans[:, :, 0] & 32767
    for (i, table) in enumerate(books):
        for (j, (b, k)) in enumerate(table):
            if k < 15:
                z = b + np.arange(1 << k) & 32767
                assert (lookup[i, z] == 127).all()
                lookup[i, z] = j
    lens = counts[np.arange(8)[:, None], lookup].astype('u1')
    return (lookup, counts, bases, lens)


def improve(w, r, c, quote):
    fn = build().improve
    fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_uint64
    r = r.copy()
    c = c.copy()
    (lookup, counts, bases, lens) = symbols(quote['books'])
    assert all((x.flags.c_contiguous for x in (w, r, c, lens))) and r.dtype == c.dtype == np.dtype('i4') and (w.dtype == np.dtype('<u2'))
    (h, d) = w.shape
    if w.size > 2**31 - 1:
        raise ValueError("Block is too large for native anchor refinement.")
    cost = fn(w.ctypes.data, h, d, r.ctypes.data, c.ctypes.data, lens.ctypes.data)
    assert cost <= quote['bits'] and r.max() - r.min() < 4096
    new = dict(quote, bits=cost, side=4 * ((cost + 31) // 32), packet=w.size + quote['metadata'] + 4 * ((cost + 31) // 32))
    return (new, r, c)


def _phase(w, r, c, quote):
    """Emit PHASE008 with eight conditional tables and bit-level row offsets."""
    (h, d) = w.shape
    group = geometry(h, d)
    (lookup, counts, bases, lens) = symbols(quote['books'])
    offset = np.zeros(h, dtype='u4')
    count = quote['bits']
    assert count < 2 ** 32
    words = (count + 31) // 32
    tail = np.zeros(words + 2, '<u4')
    bits = 0
    low = bytearray()
    for i in range(0, h, 128):
        s = slice(i, i + 128)
        n = len(w[s])
        (anchor, kind) = classes(r[s], c, 8)
        val = w[s].astype('i4') - anchor & 32767
        tags = lookup[kind, val]
        suffix = val - bases[kind, tags] & 32767

        def perm(u):
            return u.reshape(n, -1, 4, 32).transpose(0, 1, 3, 2).reshape(n, d)
        low += perm(tags | (w[s] >> 8 & 128).astype('u1')).tobytes()
        length = perm(counts[kind, tags])
        extra = perm(suffix)
        assert np.all(extra < 1 << length)
        end = np.cumsum(length.ravel(), dtype='i8').reshape(n, d) + bits
        at = end - length
        offset[s] = at[:, 0]
        bits = int(end[-1, -1])
        loc = at >> 5
        chunk = extra.astype('u8') << (at & 31).astype('u8')
        np.bitwise_or.at(tail, loc, chunk.astype('u4'))
        np.bitwise_or.at(tail, loc + 1, (chunk >> 32).astype('u4'))
    assert bits == count and len(low) == h * d
    origins = offset[::group]
    changes = offset - origins[np.arange(h) // group]
    assert int(changes.max()) < 2 ** 20 and int(r.max() - r.min()) < 2 ** 12
    meta = changes | ((r - r.min()).astype('u4') << 20)
    head = struct.pack('<8s6I', b'PHASE008', h, d, 7, words, int(r.min()), bits)
    packet = b''.join((head, (bases | counts << 16).astype('<u4').tobytes(), (c & 32767).astype('<u2').tobytes(), meta.tobytes(), origins.tobytes(), low, tail.tobytes()))
    return packet


def _vocabulary(w):
    """Deduplicate by first occurrence, verifying every hash hit byte for byte."""
    if len(w) % 32:
        raise ValueError('VOCAB032 requires a multiple of 32 source rows.')
    first = {}
    mask = np.zeros(len(w), dtype=bool)
    aliases = []
    for (i, row) in enumerate(w):
        key = hashlib.sha256(row).digest()
        j = first.setdefault(key, i)
        if i != j:
            if not np.array_equal(w[j], row):
                raise ValueError('Row digest collision.')
            mask[i] = True
            aliases.append(j)
    rank = np.cumsum(mask, dtype='i4')
    valid = np.flatnonzero(~mask)
    words = np.packbits(mask, bitorder='little').view('<u4')
    ranks = rank[31::32] - mask.reshape(-1, 32).sum(1)
    src = np.array(aliases, dtype='i4')
    target = src - rank[src]
    assert np.array_equal(valid[target], src)
    table = struct.pack('<8sIIII8x', b'VOCAB032', len(w), w.shape[1], len(valid), len(src))
    table += np.column_stack((words, ranks)).astype('<u4').tobytes() + target.astype('<u4').tobytes()
    table += bytes(-len(table) % 8)
    return (table, w[valid])


def encode_direct(w, mode):
    """Encode original, row-major BF16 words. Outer container padding is excluded."""
    _validate(w)
    if mode == 4:
        return encode_g8(w)
    if mode == 7:
        return encode_pair(w)
    if mode not in (8, 9):
        raise ValueError(f'Unknown direct packet mode {mode}.')
    prefix = b''
    if mode == 9:
        (prefix, w) = _vocabulary(w)
    (r, c) = anchors(w, chunked=(mode == 9))
    # Match the 15-bit stored representation before the phase search.
    (r, c) = (r & 32767, c & 32767)
    (q, r, c) = improve(w, r, c, measure(w, r, c, 8))
    packet = _phase(w, r, c, q)
    assert len(packet) == q["packet"]
    return prefix + packet
