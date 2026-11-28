"""Tokenizer of the streaming variant (build_limbs.py --stream): one call hashes one chunk of a longer message.

Text: 64 lowercase hex digits of the chaining value H (the IV for the first chunk), 16 lowercase hex digits of the
number of message bits before this chunk (big-endian, as in SHA-256's length field), then the chunk. The network
writes the new chaining value as 64 hex digits, so its output is the first 64 characters of the next call's text.

A chunk whose length is a positive multiple of 64 bytes is an update: its blocks are hashed without padding. Any
other chunk (0 to 63 bytes after the first chunk; any length below 1,976 bytes if the count is 0) is the last one: it
is padded with the total length, and the output is the SHA-256 digest of the whole message. A message whose length is
a multiple of 64 bytes therefore ends with an empty chunk.

Tokens: the chunk's bytes as in the original tokenizer, (byte, position, slot 0, 0, 0), then 73 blank workspace tokens
(256, position, 1 + j, s, c): s is the ASCII code of hex digit j - 9 of H on the 64 output slots j = 9..72, and c the
ASCII code of count digit j - 1 on the tokens j = 1..16 (0 elsewhere). The tokenizer only places characters; it checks
the format but computes nothing that the network uses.
"""
NPOS = 2048
WS = 73
HEX = "0123456789abcdef"


def tokens_from_bytes(state, count, chunk):
    """state: 64 hex digits; count: 16 hex digits; chunk: bytes."""
    if len(state) != 64 or len(count) != 16 or any(ch not in HEX for ch in state + count):
        raise ValueError("expected 64 + 16 lowercase hex digits before the chunk")
    bits, L = int(count, 16), len(chunk)
    if bits % 512:
        raise ValueError("the bit count must be a multiple of 512 (whole blocks)")
    if L + WS > NPOS:
        raise ValueError(f"at most {NPOS - WS} bytes per chunk")
    if bits and not (L % 64 == 0 and L > 0) and L >= 64:
        raise ValueError("after the first chunk the last chunk must be shorter than 64 bytes")
    if bits + 8 * L >= 2 ** 64:
        raise ValueError("message too long for SHA-256")
    T = [(x, i, 0, 0, 0) for i, x in enumerate(chunk)]
    for j in range(WS):
        s = ord(state[j - 9]) if 9 <= j < 73 else 0
        c = ord(count[j - 1]) if 1 <= j <= 16 else 0
        T.append((256, L + j, 1 + j, s, c))
    return T


def tokenize(text: str):
    return tokens_from_bytes(text[:64], text[64:80], text[80:].encode("utf-8"))
