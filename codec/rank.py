"""Lossless rank-64 blocks for the early Qwen2.5 3B MLP matrices.

Training affects compression, not the reconstructed words. Every predictor
coefficient, scale, correction and fallback row is part of the output.
"""
import hashlib

import numpy as np

from .direct import encode_g8
from .rank_layout import pack_cross, pack_register


def _float(words):
    return (words.astype('<u4') << 16).view('<f4')


def _bf16(values):
    u = values.astype('<f4').view('<u4')
    return ((u + 32767 + ((u >> 16) & 1)) >> 16).astype('<u2')


def _fit_factors(words):
    """Four iterations of randomized PCA followed by a Sylvester rotation."""
    x = _float(words)
    rms = np.sqrt((x * x).mean(1, keepdims=True))
    if not np.all(rms > 0):
        raise ValueError('zero or non-finite predictor row')
    x /= rms
    rng = np.random.default_rng(116)
    subspace = rng.standard_normal((x.shape[1], 76)).astype('f4')
    for _ in range(4):
        subspace = np.linalg.qr(x.T @ (x @ subspace))[0]
    projected = x @ subspace
    _, vec = np.linalg.eigh(projected.T @ projected)
    basis = (subspace @ vec[:, ::-1][:, :64]).T
    rotation = np.ones((1, 1), dtype='f4')
    for _ in range(6):
        rotation = np.block([[rotation, rotation], [rotation, -rotation]])
    directions = (rotation / np.float32(8)) @ basis

    # Each signed 12-bit integer is also represented exactly by binary16.
    be = int(np.ceil(np.log2(np.max(np.abs(directions)) / 2047)))
    b = np.rint(directions * 2.**(-be)).astype('i2')
    proj = _float(words) @ directions.T
    ae = np.ceil(np.log2(np.maximum(abs(proj).max(1), 1.e-10) / 2047)).astype('i1')
    a = np.rint(np.ldexp(proj, -ae[:, None])).astype('i2')
    ex = ae.astype('i4') + be
    if max(abs(a.astype('i4')).max(), abs(b.astype('i4')).max()) > 2047:
        raise ValueError('factor outside signed 12-bit range')
    if ex.min() < -100 or ex.max() > 90:
        raise ValueError('unsafe power-of-two scale')
    return a, b, ex


def _predict(a, b, ex):
    """Certify the fast MMA rows and the exact 16-term slow path.

    All dot products below are integer-exact in binary64. The largest possible
    magnitude over all partial sums is bounded by the larger of the two masses
    of same-sign products. Up to 2**24 every integer is exact in binary32.
    """
    x, y = a.astype('f8'), b.astype('f8')
    for start in range(0, 64, 16):
        u, v = x[:, start:start+16], y[start:start+16]
        bound = int((u*u).sum(1).max()) * int((v*v).sum(0).max())
        if bound > 2**48:
            # Cauchy-Schwarz did not suffice. Check exact positive/negative mass.
            for chunk in np.array_split(u, 12):
                if (abs(chunk) @ abs(v) + abs(chunk @ v)).max() > 2**25:
                    raise ValueError('16-term MMA fallback cannot guarantee exact integers')

    pred = np.empty((len(x), y.shape[1]), '<u2')
    slow = np.zeros(len(x), bool)
    for start in range(0, len(x), 512):
        sl = slice(start, start+512)
        dot = x[sl] @ y
        mass = (abs(dot) + abs(x[sl]) @ abs(y)) * .5
        # The worst case is 63 rounded additions with error <= 2 per step.
        if mass.max() + 126 >= 2**26:
            raise ValueError('MMA error bound exceeded')
        r, c = np.nonzero(mass > 2**24)
        v = dot[r, c]
        # Power-of-two scaling preserves normal BF16 rounding boundaries.
        uncertain = _bf16(v - 126) != _bf16(v + 126)
        slow[start + r[uncertain]] = True
        pred[sl] = _bf16(np.ldexp(dot.astype('f4'), ex[sl, None]))
    return pred, slow


def _book(count):
    """Select up to 15 disjoint dyadic-width intervals per scale group.

    Both signs have a 2048-point arc. The last label is an unrestricted
    16-bit escape. Ties prefer shorter widths, then later interval endpoints.
    """
    idx = (np.arange(2048) - 1536) & 65535
    x = np.concatenate([count[:, idx], count[:, idx ^ 32768]], axis=1)
    c = np.empty((16, 4097), 'i8')
    c[:, 0] = 0
    np.cumsum(x, axis=1, out=c[:, 1:])
    g = np.zeros_like(c)
    decisions = []
    levels = np.arange(c.shape[1], dtype='i4')
    for _ in range(15):
        score = np.zeros_like(g)
        back = np.full(c.shape, -1, 'i1')
        for k in range(12):
            width = 1 << k
            value = g[:, :-width] + (16-k)*(c[:, width:] - c[:, :-width])
            if width > 1:
                value[:, 2049-width:2048] = 0  # Do not cross the sign boundary.
            dest = score[:, width:]
            back[:, width:][value > dest] = k
            np.maximum(value, dest, out=dest)
        np.maximum.accumulate(score, axis=1, out=g)
        pos = np.maximum.accumulate(np.where(score == g, levels, 0), axis=1)
        decisions.append((pos, back))

    table = np.zeros((16, 16, 2), '<u2')
    table[:, :, 1] = 16
    lookup = np.full((16, 65536), 15, 'u1')
    for group in range(16):
        end = 4096
        for label, (where, width) in enumerate(reversed(decisions)):
            j = int(where[group, end])
            k = int(width[group, j])
            if k < 0:
                break
            end = j - (1 << k)
            base = (end % 2048 - 1536 + (end // 2048)*32768) & 65535
            table[group, label] = base, k
            lookup[group, (base + np.arange(1 << k)) & 65535] = label
    return table, lookup, int(16 * count.sum() - g[:, -1].sum())


def _corrections(w, pred, ex):
    """Translate every BF16 word bijectively relative to the predicted sign and scale."""
    rms = np.sqrt(((_float(w) - _float(pred))**2).mean(1))
    scale = ((np.maximum(rms, 2.**-100).view('u4') + 32768) >> 16).astype('i4')
    params = (scale | ((ex & 255) << 16)).astype('<u4')
    group = np.empty(w.shape, 'u1')
    residual = np.empty(w.shape, '<u2')
    count = np.zeros((16, 65536), 'i8')
    for start in range(0, len(w), 256):
        sl = slice(start, start+256)
        mag = (pred[sl] & 32767).astype('i4')
        sd = scale[sl, None]
        g = np.clip(((mag - sd) >> 6) + 5, 0, 15)
        v = ((w[sl] ^ (pred[sl] & 32768)) - np.maximum(mag, sd)) & 65535
        group[sl], residual[sl] = g, v
        count += np.bincount((g*65536 + v).ravel(), minlength=count.size).reshape(count.shape)
    table, lookup, expected = _book(count)
    tags = lookup[group, residual]
    lengths = np.empty_like(tags)
    for start in range(0, len(w), 256):
        sl = slice(start, start+256)
        item = table[group[sl], tags[sl]]
        lengths[sl] = item[:, :, 1]
        residual[sl] -= item[:, :, 0]  # Modulo 65536.
    if int(lengths.sum()) != expected:
        raise ValueError('interval book cost mismatch')
    return table, params, tags, lengths, residual


def encode_rank(w: np.ndarray, i: int, t: str) -> bytes:
    """Encode an original, untransposed uint16 gate, up or down tensor."""
    if i not in (1, 2, 3, 4, 6, 7) or t not in ('gate', 'up', 'down'):
        raise ValueError('unsupported rank block')
    if w.dtype != np.dtype('<u2'):
        raise TypeError('expected little-endian uint16 BF16 words')
    raw = np.ascontiguousarray(w)
    rows = raw.T if t == 'down' else raw
    if rows.shape != (11008, 2048):
        raise ValueError('unexpected Qwen MLP shape')
    digest = hashlib.sha256(raw).digest()
    floats = _float(rows)
    selected = np.sqrt((floats * floats).mean(1)) < .01
    del floats
    if not 76 <= selected.sum() < len(rows):
        raise ValueError('insufficient rank or direct rows')
    words = np.ascontiguousarray(rows[selected])
    a, b, ex = _fit_factors(words)
    pred, slow = _predict(a, b, ex)
    fields = _corrections(words, pred, ex)
    del words, pred
    direct = np.ascontiguousarray(rows[~selected])
    fallback = encode_g8(direct)
    if t == 'down':
        return pack_cross(digest, selected, slow, a, b, fields, fallback, direct)
    return pack_register(digest, selected, slow, a, b, fields, fallback)
