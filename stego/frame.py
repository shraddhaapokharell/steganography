"""Frame = 4-byte length header + payload, as an array of bits."""

import struct

import numpy as np

HEADER_BITS = 32


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits).tobytes()


def make_frame(payload: bytes) -> np.ndarray:
    return bytes_to_bits(struct.pack(">I", len(payload)) + payload)
