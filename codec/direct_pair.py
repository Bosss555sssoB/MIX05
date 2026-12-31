"""PAIRX064 packet layout with the fixed MIX05 dyadic rectangle dictionary."""

import struct
import numpy as np

# Each entry specifies two lower bounds and two log2 widths. Later
# rectangles override earlier ones. The final escape spans all pairs.
# These format constants were selected using calibration histograms.
_RECTANGLES = (
    (0, 0, 5, 5), (12, 13, 3, 3), (6, 21, 3, 3), (14, 21, 1, 3),
    (27, 12, 1, 3), (20, 12, 1, 3), (16, 18, 2, 2), (26, 12, 0, 3),
    (25, 12, 0, 3), (24, 10, 0, 3), (23, 12, 0, 3), (22, 12, 0, 3),
    (16, 27, 2, 1), (16, 22, 2, 1), (27, 27, 1, 1), (27, 22, 1, 1),
    (27, 20, 1, 1), (20, 27, 1, 1), (20, 22, 1, 1), (20, 20, 1, 1),
    (16, 26, 2, 0), (16, 25, 2, 0), (16, 24, 2, 0), (27, 26, 1, 0),
    (27, 25, 1, 0), (27, 24, 1, 0), (26, 27, 0, 1), (26, 20, 0, 1),
    (25, 27, 0, 1), (25, 20, 0, 1), (24, 27, 0, 1), (24, 20, 0, 1),
    (24, 18, 0, 1), (23, 27, 0, 1), (23, 22, 0, 1), (23, 20, 0, 1),
    (22, 27, 0, 1), (22, 22, 0, 1), (22, 20, 0, 1), (20, 26, 1, 0),
    (20, 25, 1, 0), (20, 24, 1, 0), (26, 26, 0, 0), (26, 25, 0, 0),
    (26, 24, 0, 0), (26, 23, 0, 0), (26, 22, 0, 0), (25, 26, 0, 0),
    (25, 25, 0, 0), (25, 24, 0, 0), (25, 23, 0, 0), (25, 22, 0, 0),
    (24, 26, 0, 0), (24, 25, 0, 0), (24, 24, 0, 0), (24, 23, 0, 0),
    (24, 22, 0, 0), (23, 26, 0, 0), (23, 25, 0, 0), (23, 24, 0, 0),
    (22, 26, 0, 0), (22, 25, 0, 0), (22, 24, 0, 0), (0, 0, 9, 9),
)


def encode_pair(w):
    (h, d) = w.shape
    assert w.dtype == np.dtype('<u2') and d % 128 == 0 and (h % 4 == 0)
    row = np.empty(h, np.int32)
    coarse = ((w & 32767) >> 6).astype('i2')
    for i in range(0, h, 128):
        a = coarse[i:i + 128]
        row[i:i + len(a)] = np.partition(a, d // 2, axis=1)[:, d // 2]
    col = np.empty(d, np.int32)
    for j in range(0, d, 128):
        a = coarse[:, j:j + 128] - row[:, None]
        col[j:j + 128] = np.partition(a, h // 2, axis=0)[h // 2]
    row -= 24

    def hi(i):
        z = coarse[i:i + 128]
        q = z - row[i:i + len(z), None] - col & 511
        pairs = q.reshape(len(z), -1, 4, 32).transpose(0, 1, 3, 2).reshape(len(z), -1, 2)
        return pairs[:, :, 0] * 512 + pairs[:, :, 1]
    # Assign the shortest matching rectangle; the last tag is the fallback.
    book = _RECTANGLES
    lookup = np.full((512, 512), 63, np.int32)
    for (t, (x, y, k, l)) in enumerate(book):
        if k < 9:
            lookup[x:x + (1 << k), y:y + (1 << l)] = t
    codes = np.array([x + (y << 9) + (k << 18) + (l << 22) for (x, y, k, l) in book], '<u4')
    meta = struct.pack('<8sII', b'PAIRX064', h, d) + codes.tobytes() + col.astype('<i2').tobytes()
    (xx, yy, kk, ll) = np.array(book, np.int32).T
    anchors = np.empty((h, 2), '<u4')
    anchors[:, 0] = row & 511
    fixed = bytearray()
    tail = bytearray()
    for i in range(0, h, 128):
        ids = hi(i)
        r = len(ids)
        tags = lookup.ravel()[ids]
        z = w[i:i + r].reshape(r, -1, 4, 32).transpose(0, 1, 3, 2)
        low = (z & 63 | z >> 15 << 6).astype('<u4')
        z0 = low[..., 0] | low[..., 1] << 7 | low[..., 2] << 14 | low[..., 3] << 21
        tc = tags.reshape(r, -1, 32, 2).astype('<u4')
        upper = tc[..., 0] | tc[..., 1] << 6
        fixed.extend((z0 | upper << 28).tobytes())
        fixed.extend((upper >> 4).astype('u1').tobytes())
        bits = ((ids >> 9) - xx[tags] | (ids & 511) - yy[tags] << kk[tags]).astype('<u8')
        size = kk[tags] + ll[tags]
        assert np.all(bits < np.left_shift(np.uint64(1), size.astype('u8')))
        end = size.cumsum(1, dtype='i8')
        start = end - size
        words = (end[:, -1] + 31) // 32
        pre = words.cumsum() - words
        anchors[i:i + r, 1] = len(tail) // 4 + pre
        address = (start >> 5) + pre[:, None]
        chunk = bits << (start & 31).astype('<u8')
        dest = np.zeros(int(words.sum()) + 2, '<u4')
        np.bitwise_or.at(dest, address, chunk.astype('<u4'))
        np.bitwise_or.at(dest, address + 1, (chunk >> 32).astype('<u4'))
        tail.extend(dest[:-2].tobytes())
    assert len(fixed) * 8 == 10 * h * d
    packet = meta + anchors.tobytes() + fixed + tail + bytes(8)
    # Redundant masks and shifts are part of the on-disk GPU layout.
    lut = []
    for (x, y, k, l) in book:
        lut.extend([x | ((16 - k) << 9) | (y << 16) | ((k + l) << 27),
                    ((1 << k) - 1) | (((1 << l) - 1) << 16)])
    return packet + np.array(lut, dtype='<u4').tobytes()
