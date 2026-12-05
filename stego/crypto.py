"""AES-256-GCM encryption with a PBKDF2-SHA256 key."""

from Crypto.Cipher import AES
from Crypto.Hash import SHA256
from Crypto.Protocol.KDF import PBKDF2
from Crypto.Random import get_random_bytes

ITERATIONS = 600_000


def derive_key(passphrase: str, salt: bytes) -> bytes:
    return PBKDF2(passphrase.encode("utf-8"), salt, dkLen=32,
                  count=ITERATIONS, hmac_hash_module=SHA256)


def encrypt(plaintext: bytes, passphrase: str) -> bytes:
    """Returns salt (16) + IV (12) + ciphertext + tag (16)."""
    salt = get_random_bytes(16)
    iv = get_random_bytes(12)
    cipher = AES.new(derive_key(passphrase, salt), AES.MODE_GCM, nonce=iv)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)
    return salt + iv + ciphertext + tag


def decrypt(envelope: bytes, passphrase: str) -> bytes:
    """Raises ValueError if the passphrase is wrong or the data is damaged."""
    if len(envelope) < 44:
        raise ValueError("No valid hidden message found")
    salt, iv = envelope[:16], envelope[16:28]
    ciphertext, tag = envelope[28:-16], envelope[-16:]
    cipher = AES.new(derive_key(passphrase, salt), AES.MODE_GCM, nonce=iv)
    return cipher.decrypt_and_verify(ciphertext, tag)
