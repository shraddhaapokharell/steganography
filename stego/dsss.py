"""Direct-sequence spread spectrum with host-interference cancellation."""

import hashlib

import numpy as np

SPREADING_FACTOR = 2048
STRENGTH = 0.003  # margin relative to the loudness of each block
FLOOR = 0.0003    # smallest margin, used in silent parts


def pn_sequence(passphrase: str) -> np.ndarray:
    """Secret +1/-1 sequence generated from the passphrase."""
    key = hashlib.pbkdf2_hmac(
        "sha256", passphrase.encode("utf-8"), b"audio-stego/pn-sequence/v1", 600_000
    )
    stream = hashlib.shake_256(key).digest(SPREADING_FACTOR // 8)
    bits = np.unpackbits(np.frombuffer(stream, dtype=np.uint8))
    return 2.0 * bits - 1.0


def embed(audio: np.ndarray, bits: np.ndarray, pn: np.ndarray, step: float = 0.0) -> np.ndarray:
    """Hides bits in one channel of audio (floats from -1 to 1).

    step is the size of one sample level in the saved file.
    """
    if len(bits) * len(pn) > len(audio):
        raise ValueError("Message too long for this audio file")
    stego = audio.copy()
    for i, bit in enumerate(bits):
        segment = slice(i * len(pn), (i + 1) * len(pn))
        block = audio[segment]
        host = np.dot(block, pn) / np.dot(pn, pn)
        sign = 1.0 if bit else -1.0
        margin = max(FLOOR, step, STRENGTH * np.sqrt(np.mean(block ** 2)))
        # change the block only if it does not already carry this bit strongly enough
        if sign * host < margin:
            # leave headroom first, so the saved file does not clip the change away
            limit = 1.0 - abs(sign * margin - host) - 2 * margin - step
            block = np.clip(block, -limit, limit)
            host = np.dot(block, pn) / np.dot(pn, pn)
            stego[segment] = block + (sign * margin - host) * pn
    return stego


def extract(audio: np.ndarray, pn: np.ndarray, num_bits: int, start_bit: int = 0) -> np.ndarray:
    """Reads num_bits hidden bits, beginning at start_bit."""
    size = len(pn)
    blocks = audio[start_bit * size:(start_bit + num_bits) * size]
    blocks = blocks[:len(blocks) // size * size].reshape(-1, size)
    return (blocks @ pn > 0).astype(np.uint8)
