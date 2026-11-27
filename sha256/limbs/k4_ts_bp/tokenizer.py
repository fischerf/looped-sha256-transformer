"""Byte-level tokenizer: one token per UTF-8 byte of the text, then 73 blank workspace tokens.

Fields: (byte value 0..255, or 256 for a blank token; position; slot: 0 for a text byte, 1 + j for workspace
token j). The suffix is the same for every text: the network writes its padding, its registers and its 64 hex
digits into these tokens. Nothing here depends on the content of the text beyond its bytes.
"""
NPOS = 2048
WS = 73


def tokenize(text: str):
    b = text.encode("utf-8")
    if len(b) + WS > NPOS:
        raise ValueError(f"at most {NPOS - WS} bytes")
    return [(x, i, 0) for i, x in enumerate(b)] + [(256, len(b) + j, 1 + j) for j in range(WS)]
