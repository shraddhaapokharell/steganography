"""Reading and writing 8, 16 and 32-bit PCM WAV files."""

import wave
from pathlib import Path

import numpy as np

# bit depth -> (sample type, value of silence, scale)
FORMATS = {
    8: (np.uint8, 128, 128.0),
    16: (np.int16, 0, 32768.0),
    32: (np.int32, 0, 2147483648.0),
}


def read_wav(path):
    """Returns (samples shaped [frames, channels] from -1 to 1, rate, bit depth)."""
    with wave.open(str(path), "rb") as wav:
        channels, width = wav.getnchannels(), wav.getsampwidth()
        rate = wav.getframerate()
        data = wav.readframes(wav.getnframes())
    depth = width * 8
    if depth not in FORMATS:
        raise ValueError(f"Unsupported bit depth: {depth}")
    dtype, middle, scale = FORMATS[depth]
    samples = (np.frombuffer(data, dtype=dtype).astype(np.float64) - middle) / scale
    return samples.reshape(-1, channels), rate, depth


def write_wav(path, samples, rate, depth):
    dtype, middle, scale = FORMATS[depth]
    info = np.iinfo(dtype)
    data = np.round(samples * scale + middle).clip(info.min, info.max).astype(dtype)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(samples.shape[1])
        wav.setsampwidth(depth // 8)
        wav.setframerate(rate)
        wav.writeframes(data.tobytes())
