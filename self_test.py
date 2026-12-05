"""Self-test for the core algorithm. Needs no audio files: python self_test.py"""

import tempfile
from pathlib import Path

import numpy as np

from stego import audio, crypto, dsss, frame

MESSAGE = "Meet at 9pm."
PASSPHRASE = "test passphrase"


def read_back(samples, passphrase):
    """Extracts and decrypts the message hidden in one channel."""
    pn = dsss.pn_sequence(passphrase)
    header = dsss.extract(samples, pn, frame.HEADER_BITS)
    length = int.from_bytes(frame.bits_to_bytes(header), "big")
    bits = dsss.extract(samples, pn, length * 8, start_bit=frame.HEADER_BITS)
    return crypto.decrypt(frame.bits_to_bytes(bits), passphrase).decode()


def main():
    bits = frame.make_frame(crypto.encrypt(MESSAGE.encode(), PASSPHRASE))
    pn = dsss.pn_sequence(PASSPHRASE)
    noise = np.random.default_rng(1).normal(0, 0.1, (len(bits) * len(pn), 2))
    stego = noise.copy()
    stego[:, 0] = dsss.embed(noise[:, 0], bits, pn)

    # 1. The message survives being saved as a 16-bit WAV file
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.wav"
        audio.write_wav(path, stego, 44100, 16)
        saved = audio.read_wav(path)[0]
    assert read_back(saved[:, 0], PASSPHRASE) == MESSAGE
    print("PASS: message hidden, saved and read back")

    # 2. The second channel is not changed (beyond 16-bit rounding)
    assert np.abs(saved[:, 1] - noise[:, 1]).max() <= 0.5 / 32768
    print("PASS: second channel left alone")

    # 3. A wrong passphrase must not reveal the message
    try:
        read_back(saved[:, 0], "wrong passphrase")
    except ValueError:
        print("PASS: wrong passphrase rejected")
    else:
        raise AssertionError("A wrong passphrase was accepted")

    # 4. A message that does not fit is refused
    try:
        dsss.embed(noise[:1000, 0], bits, pn)
    except ValueError:
        print("PASS: too-long message rejected")
    else:
        raise AssertionError("A too-long message was accepted")

    print("All self-tests passed.")


if __name__ == "__main__":
    main()