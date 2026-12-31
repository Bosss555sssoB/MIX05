"""M4 register packing and lossless side streams for the two rank formats."""
import struct

import numpy as np


# An M4 SIMD group holds one 8x8 matrix. Each of the 32 lanes owns two
# adjacent entries. The decoder uses this same physical lane order.
_lane = np.arange(32)
_row = ((_lane >> 1) & 3) + 4*(_lane >> 4)
_col = (_lane % 2)*2 + 4*((_lane >> 3) % 2)
_ORDER = (8*_row[:, None] + _col[:, None] + np.arange(2)).ravel()


def _u32(v):
    return np.asarray(v, dtype='<u4').tobytes()


def _pairs(v):
    x = v[..., 0] & 4095
    y = v[..., 1] & 4095
    return np.stack((x, (x >> 8) | (y << 4), y >> 4), axis=-1).astype('u1')


def _streams(lengths, values):
    """Concatenate LSB-first fields, aligning the start of each row to 32 bits."""
    offsets, tail = [], bytearray()
    for start in range(0, len(lengths), 16):
        sl = slice(start, start+16)
        width = lengths[sl].astype('i4')
        if np.any(values[sl] >= (1 << width)):
            raise ValueError('suffix does not fit its label')
        end = width.cumsum(1, dtype='i4')
        words = (end[:, -1] + 31) >> 5
        first = words.cumsum() - words
        offsets.extend((len(tail)//4 + first).tolist())
        at = end - width + 32*first[:, None]
        loc = at >> 5
        part = values[sl].astype('u8') << (at & 31).astype('u8')
        out = np.zeros(int(words.sum())+2, '<u4')
        np.bitwise_or.at(out, loc, part.astype('u4'))
        np.bitwise_or.at(out, loc+1, (part >> 32).astype('u4'))
        if out[-2:].any():
            raise ValueError('suffix crosses end of stream')
        tail += out[:-2].tobytes()
    return _u32(offsets), tail


def pack_register(digest, selected, slow, a, b, fields, fallback):
    """MMAREG12 stores slow panels first and appends a complete direct packet."""
    h, d = len(selected), b.shape[1]
    n = len(a)
    table, params, tags, lengths, residual = fields
    order = np.r_[np.flatnonzero(slow), np.flatnonzero(~slow)]
    mapping = np.r_[np.flatnonzero(selected)[order], np.flatnonzero(~selected)]
    # A final partial panel repeats the last real row. No mapping is added.
    perm = np.r_[order, np.full((-n) % 8, order[-1], int)]
    m = len(perm)
    panels = (int(slow.sum()) + 7) // 8
    coeff = a[perm].reshape(-1, 8, 8, 8).transpose(0, 2, 1, 3)
    lanes = coeff.reshape(-1, 8, 64)[:, :, _ORDER].reshape(-1, 8, 32, 2)
    pairs = _pairs(lanes.transpose(0, 2, 1, 3))
    packed = np.ascontiguousarray(pairs).reshape(-1).view('<u4').reshape(-1, 32, 6)
    compact = packed.transpose(0, 2, 1).tobytes()

    def scatter(z):
        block = z[perm].reshape(-1, 8, 64, 4, 8).transpose(0, 2, 3, 1, 4)
        return block.reshape(-1, 64, 4, 64)[:, :, :, _ORDER].reshape(-1, 64, 4, 32, 2)

    labels = scatter(tags).transpose(0, 1, 3, 2, 4).reshape(-1, 8)
    shifts = 4*np.arange(8, dtype='u4')
    low = _u32(np.sum(labels.astype('u4') << shifts, axis=1, dtype='u4'))
    shape = (m//8, 8*d)
    offsets, tail = _streams(scatter(lengths).reshape(shape), scatter(residual).reshape(shape))
    body = b''.join((table.tobytes(), mapping.astype('<u2').tobytes(),
                     b.astype('<f2').tobytes(), compact, _u32(params[perm]),
                     offsets, low, tail, bytes(8)))
    body += bytes(-len(body) % 8)
    head = struct.pack('<8s6I32s', b'MMAREG12', h, d, n, panels,
                       (64+len(body))//4, len(tail)//4, digest)
    return head + body + fallback


def pack_cross(digest, selected, slow, a, b, fields, fallback, direct):
    """CROSS016 stripes outputs across the original input-neuron order."""
    h, d = len(selected), b.shape[1]
    n = len(a)
    table, row_params, labels, widths, values = fields
    before = np.cumsum(selected) - selected
    where = np.empty(h, '<u2')
    where[selected] = np.arange(n) + 32768
    where[~selected] = np.arange(h-n)
    unsafe = np.zeros(h, bool)
    unsafe[selected] = slow
    slow_panels = unsafe.reshape(-1, 8).any(1)
    panels = (before[::8] + 32768*slow_panels).astype('<u2')

    # Direct labels are reused, but the original G8 suffix order and offsets
    # are replaced by the joint stream addresses of the cross layout.
    if struct.unpack_from('<8sIII', fallback) != (b'BF8DIR07', h-n, d, 7):
        raise ValueError('invalid fallback block')
    other = np.frombuffer(fallback, '<u4', 128, 32)
    col = np.frombuffer(fallback, '<u2', d, 544)
    generic = np.frombuffer(fallback, '<u4', 2*(h-n), 544+2*d).reshape(-1, 2)
    raw = np.frombuffer(fallback, 'u1', (h-n)*d, 544+2*d+8*(h-n))
    ordinary = raw.reshape(-1, 32, 4).transpose(0, 2, 1).reshape(h-n, d)
    params = np.empty(h, '<u4')
    params[selected], params[~selected] = row_params, generic[:, 0]
    width = np.empty((h, d), 'u1')
    extra = np.empty((h, d), '<u2')
    width[selected], extra[selected] = widths, values
    idx = np.flatnonzero(~selected)
    for start in range(0, len(idx), 256):
        sl = slice(start, start+256)
        codes, w = ordinary[sl], direct[sl]
        entry = other[codes & 127]
        if not np.array_equal(w >> 15, codes >> 7):
            raise ValueError('direct row sign mismatch')
        width[idx[sl]] = entry >> 16
        extra[idx[sl]] = (w.astype('i4') - generic[sl, :1] - col - entry) & 32767

    coeff = _pairs(a.reshape(n, 8, 4, 2).transpose(0, 2, 1, 3)).tobytes()
    pos = (2*np.arange(h) - before)*8
    low = np.empty((128, (2*h-n)*8), 'u1')
    for mask, codes in ((selected, labels), (~selected, ordinary)):
        t = codes.reshape(-1, 128, 16)
        data = (t[:, :, ::2] | (t[:, :, 1::2] << 4)) if mask is selected else t
        low[:, pos[mask, None] + np.arange(data.shape[-1])] = data.transpose(1, 0, 2)

    def stripe(z):
        grouped = z.reshape(h//32, 4, 8, d//16, 2, 8).transpose(3, 1, 0, 4, 2, 5)
        return grouped.reshape(512, h//32, 2, 64)[:, :, :, _ORDER].reshape(512, -1)

    offsets, tail = _streams(stripe(width), stripe(extra))
    head = struct.pack('<8s6I32s', b'CROSS016', d, h, n, int(slow_panels.sum()),
                       int(width.sum()), len(tail)//4, digest)
    return b''.join((head, table.tobytes(), where.tobytes(), params.tobytes(),
                     panels.tobytes(), other.tobytes(), col.tobytes(),
                     b.astype('<f2').tobytes(), coeff, offsets, low.tobytes(),
                     tail, bytes(8)))
