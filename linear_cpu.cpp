// BL12 CPU unpacker. Both buffers are contiguous, little-endian and disjoint.
// The caller owns the buffers for this synchronous call. No scratch tensor.
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {
using Byte = std::uint8_t;
using Size = std::size_t;

inline std::uint32_t read32(const Byte* src) {
    std::uint32_t word;
    std::memcpy(&word, src, sizeof(word));
    return word;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline void expand16(const Byte* low, uint8x16_t exponents, Byte* out) {
    const auto fraction = vld1q_u8(low);
    const uint8x16x2_t bytes = {{
        vsliq_n_u8(fraction, exponents, 7), // 7 fraction bits + low exponent bit
        vsriq_n_u8(fraction, exponents, 1)  // sign bit + high 7 exponent bits
    }};
    vst2q_u8(out, bytes);
}
#endif
}  // namespace

extern "C" int mix05_unpack_bl12(const Byte* packet, Size bytes,
                                  Byte* out, Size count) noexcept {
    if (!packet || !out || bytes < 16 || !count || count > UINT32_MAX ||
        count > SIZE_MAX / 2 || std::memcmp(packet, "BL12", 4) != 0 ||
        std::uint64_t(read32(packet + 4)) * read32(packet + 8) != count ||
        packet[12] > 240) return 1;
    const Size end = 16 + count + (count + 1) / 2;
    if (end > bytes || (bytes - end) % 5) return 1;
    const auto base = packet[12];
    const Byte* low = packet + 16;
    const Byte* pairs = low + count;
    Size i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const auto bias = vdupq_n_u8(base);
    const auto mask = vdupq_n_u8(15);
    for (; i + 32 <= count; i += 32) {
        const auto nibbles = vld1q_u8(pairs + i / 2);
        const auto even = vaddq_u8(bias, vandq_u8(nibbles, mask));
        const auto odd = vaddq_u8(bias, vshrq_n_u8(nibbles, 4));
        expand16(low + i, vzip1q_u8(even, odd), out + 2 * i);
        expand16(low + i + 16, vzip2q_u8(even, odd), out + 2 * i + 32);
    }
#endif
    // Also covers the entire packet on non-NEON hosts and the odd last word.
    for (; i < count; ++i) {
        const auto f = low[i];
        const auto e = base + ((pairs[i / 2] >> (4 * (i & 1))) & 15);
        out[2*i] = Byte((f & 127) | (e << 7));
        out[2*i+1] = Byte((f & 128) | (e >> 1));
    }
    for (Size pos = end; pos < bytes; pos += 5) {
        const Size j = read32(packet + pos);
        if (j >= count) return 2;
        const auto e = packet[pos + 4];
        out[2*j] = Byte((out[2*j] & 127) | (e << 7));
        out[2*j+1] = Byte((out[2*j+1] & 128) | (e >> 1));
    }
    return 0;
}
