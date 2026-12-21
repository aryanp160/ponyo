"""Deterministic entropy coders used by Ponyo."""
from __future__ import annotations

_TOP = 1 << 32
_HALF = 1 << 31
_Q1 = 1 << 30
_Q3 = 3 << 30


def encode_bytes(data: bytes) -> bytes:
    low, high, pending = 0, _TOP - 1, 0
    emitted: list[int] = []
    freq = [1] * 256

    def emit(bit: int) -> None:
        nonlocal pending
        emitted.append(bit)
        emitted.extend([1 - bit] * pending)
        pending = 0

    for symbol in data:
        total = sum(freq)
        cumulative = sum(freq[:symbol])
        span = high - low + 1
        high = low + (span * (cumulative + freq[symbol]) // total) - 1
        low = low + (span * cumulative // total)
        while True:
            if high < _HALF:
                emit(0)
            elif low >= _HALF:
                emit(1)
                low -= _HALF
                high -= _HALF
            elif low >= _Q1 and high < _Q3:
                pending += 1
                low -= _Q1
                high -= _Q1
            else:
                break
            low = (low << 1) & (_TOP - 1)
            high = ((high << 1) | 1) & (_TOP - 1)
        freq[symbol] += 1
        if sum(freq) >= 1 << 15:
            freq = [max(1, value // 2) for value in freq]
    pending += 1
    emit(0 if low < _Q1 else 1)
    packed = bytearray((len(emitted) + 7) // 8)
    for index, bit in enumerate(emitted):
        packed[index // 8] |= bit << (7 - index % 8)
    return len(emitted).to_bytes(8, "big") + bytes(packed)


def decode_bytes(payload: bytes, output_size: int) -> bytes:
    if len(payload) < 8:
        raise ValueError("truncated arithmetic stream")
    bit_count = int.from_bytes(payload[:8], "big")
    if output_size < 0 or output_size > 1_000_000_000 or bit_count > (len(payload) - 8) * 8:
        raise ValueError("invalid arithmetic stream length")
    packed = payload[8:]
    position = 0

    def read_bit() -> int:
        nonlocal position
        if position >= bit_count:
            return 0
        bit = (packed[position // 8] >> (7 - position % 8)) & 1
        position += 1
        return bit

    code = 0
    for _ in range(32):
        code = (code << 1) | read_bit()
    low, high = 0, _TOP - 1
    freq = [1] * 256
    out = bytearray()
    for _ in range(output_size):
        total = sum(freq)
        span = high - low + 1
        value = ((code - low + 1) * total - 1) // span
        cumulative = 0
        symbol = 0
        for symbol, frequency in enumerate(freq):
            if cumulative + frequency > value:
                break
            cumulative += frequency
        high = low + (span * (cumulative + freq[symbol]) // total) - 1
        low = low + (span * cumulative // total)
        while True:
            if high < _HALF:
                pass
            elif low >= _HALF:
                low -= _HALF
                high -= _HALF
                code -= _HALF
            elif low >= _Q1 and high < _Q3:
                low -= _Q1
                high -= _Q1
                code -= _Q1
            else:
                break
            low = (low << 1) & (_TOP - 1)
            high = ((high << 1) | 1) & (_TOP - 1)
            code = ((code << 1) | read_bit()) & (_TOP - 1)
        freq[symbol] += 1
        if sum(freq) >= 1 << 15:
            freq = [max(1, frequency // 2) for frequency in freq]
        out.append(symbol)
    return bytes(out)


def encode_rice(values, channels: int) -> bytes:
    """Encode zig-zag residuals using a causal per-channel adaptive Rice parameter."""
    if channels not in (3, 4):
        raise ValueError("Rice channel count must be three or four")
    output = bytearray()
    current = 0
    used = 0
    averages = [8] * channels

    def write_bit(bit: int) -> None:
        nonlocal current, used
        current = (current << 1) | bit
        used += 1
        if used == 8:
            output.append(current)
            current = 0
            used = 0

    for index, raw_value in enumerate(values):
        value = int(raw_value)
        if value < 0:
            raise ValueError("Rice symbols must be non-negative")
        channel = index % channels
        parameter = max(0, min(10, averages[channel].bit_length() - 1))
        quotient = value >> parameter
        if quotient > 1_000_000:
            raise ValueError("Rice quotient exceeds safety limit")
        for _ in range(quotient):
            write_bit(0)
        write_bit(1)
        for shift in range(parameter - 1, -1, -1):
            write_bit((value >> shift) & 1)
        averages[channel] = max(1, (averages[channel] * 31 + value + 16) // 32)
    if used:
        output.append(current << (8 - used))
    return bytes(output)


def decode_rice(payload: bytes, symbol_count: int, channels: int) -> list[int]:
    """Decode the deterministic causal per-channel adaptive Rice residual stream."""
    if symbol_count < 0 or channels not in (3, 4):
        raise ValueError("invalid Rice stream dimensions")
    bit_count = len(payload) * 8
    position = 0
    averages = [8] * channels

    def read_bit() -> int:
        nonlocal position
        if position >= bit_count:
            raise ValueError("truncated Rice stream")
        bit = (payload[position // 8] >> (7 - position % 8)) & 1
        position += 1
        return bit

    values: list[int] = []
    for index in range(symbol_count):
        channel = index % channels
        parameter = max(0, min(10, averages[channel].bit_length() - 1))
        quotient = 0
        while read_bit() == 0:
            quotient += 1
            if quotient > 1_000_000:
                raise ValueError("Rice quotient exceeds safety limit")
        remainder = 0
        for _ in range(parameter):
            remainder = (remainder << 1) | read_bit()
        value = (quotient << parameter) | remainder
        values.append(value)
        averages[channel] = max(1, (averages[channel] * 31 + value + 16) // 32)
    return values
