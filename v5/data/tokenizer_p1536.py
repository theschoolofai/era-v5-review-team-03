"""The frozen G3 tokenizer p1536 as the byte table KAS and KE-gram need (rows [V, P] uint8, lengths [V]).  [v5prod/v5/data/tokenizer_p1536.py]
New file. Source: teams/03-tokenizer/release/README.md (p1536, frozen 16 Nov; tokenizer.json sha256 e6b93a93...; 131,072 ids; 356 special tokens; eos 130822).
The file is read only and verified by sha256 before use. Byte-level BPE (decoder ByteLevel): a vocab string maps to its bytes through the inverse of the GPT-2
bytes_to_unicode table; a special (added) token is the UTF-8 of its content. Path: $V5_TOKENIZER, else the job-host copy $V5_LAB/inputs/tokenizer_p1536.json,
read when token_bytes() is called (not at import).
Bytes are those of the NORMALIZED text: p1536's normalizer (NFC, then Malayalam chillu and Bengali/Gurmukhi nukta joins) runs before encoding, so for
encode(text).ids the lengths sum to len(normalizer(text) as UTF-8), not len(text). Stored text is NFC, but the joins still change about 1.5% of docs
(216 of 14,459 sample-v0 held-out docs), so a bits-per-byte denominator must say which of the two it counts.
EOS and the special-token count are checked on every load, also with verify=False."""
from __future__ import annotations
import hashlib, json, os
from typing import List, Optional, Tuple
import numpy as np

P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
DEFAULT = os.environ.get("V5_TOKENIZER") or os.path.expandvars("$V5_LAB/inputs/tokenizer_p1536.json")   # import-time value, kept for callers; use default_path()
VOCAB, EOS = 131072, 130822
EOS_TEXT, N_SPECIAL = "<|endoftext|>", 356


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_INV = {u: b for b, u in _bytes_to_unicode().items()}
_TO_LATIN1 = {**{c: 0xFFFF for c in range(256)}, **{ord(u): b for u, b in _INV.items()}}   # str.translate maps each ByteLevel char to the
# char of its byte, in C; any other char below 256 becomes U+FFFF and every char above 255 stays, so latin-1 encoding refuses both


def default_path() -> str:
    """$V5_TOKENIZER, else $V5_LAB/inputs/tokenizer_p1536.json, read now (an unset variable is an error, not a literal '$V5_LAB' path)."""
    if os.environ.get("V5_TOKENIZER"):
        return os.environ["V5_TOKENIZER"]
    if not os.environ.get("V5_LAB"):
        raise FileNotFoundError("set V5_TOKENIZER to the frozen p1536 tokenizer.json (or V5_LAB to the job-host folder)")
    return os.path.join(os.environ["V5_LAB"], "inputs", "tokenizer_p1536.json")


def token_bytes(path: Optional[str] = None, verify: bool = True) -> List[bytes]:
    path = path or default_path()
    with open(path, "rb") as f: raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if verify and digest != P1536_SHA256:
        raise ValueError(f"{path}: not the frozen p1536 tokenizer (sha256 {digest[:12]} != {P1536_SHA256[:12]})")
    t = json.loads(raw)
    out: List[Optional[bytes]] = [None] * VOCAB

    def bad_id(i):
        return not isinstance(i, int) or not 0 <= i < VOCAB

    for s, i in t["model"]["vocab"].items():
        if bad_id(i): raise ValueError(f"vocab entry {s!r} has id {i!r}, outside 0..{VOCAB - 1}")
        if out[i] is not None: raise ValueError(f"id {i} appears twice in model.vocab")
        try: out[i] = s.translate(_TO_LATIN1).encode("latin-1")
        except UnicodeEncodeError: raise ValueError(f"vocab entry {s!r} (id {i}) has a character outside the ByteLevel table") from None
    for a in t["added_tokens"]:
        if bad_id(a["id"]): raise ValueError(f"added token {a['content']!r} has id {a['id']!r}, outside 0..{VOCAB - 1}")
        c = a["content"].encode("utf-8")
        if out[a["id"]] not in (None, c): raise ValueError(f"added token {a['content']!r} (id {a['id']}) differs from model.vocab's {out[a['id']]!r}")
        out[a["id"]] = c
    missing = [i for i, b in enumerate(out) if b is None]
    if missing: raise ValueError(f"{len(missing)} ids without a token, first {missing[:5]}")
    n_special = sum(1 for a in t["added_tokens"] if a.get("special"))
    if n_special != N_SPECIAL: raise ValueError(f"{n_special} special tokens, the frozen p1536 has {N_SPECIAL}")
    if out[EOS] != EOS_TEXT.encode(): raise ValueError(f"id {EOS} is {out[EOS]!r}, EOS must be {EOS_TEXT!r}")
    return out


def kas_rows(path: Optional[str] = None, max_pos: Optional[int] = None, verify: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """rows [V, P] uint8 (zero padded), lengths [V] int64, P = the longest token (must fit KAS MAX_POS)."""
    tb = token_bytes(path, verify)
    from v5.model.embedding_head import MAX_POS
    lens = np.fromiter((len(b) for b in tb), dtype=np.int64, count=VOCAB)
    P = int(lens.max()); lim = MAX_POS if max_pos is None else max_pos
    if P > lim: raise ValueError(f"a p1536 token has {P} bytes, more than KAS MAX_POS {lim}")
    if int(lens.min()) < 1: raise ValueError("a token with 0 bytes")
    flat = np.frombuffer(b"".join(tb), dtype=np.uint8)                       # one copy, no per-row Python loop
    rows = np.zeros((VOCAB, P), dtype=np.uint8)
    rows[np.repeat(np.arange(VOCAB), lens), np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)] = flat
    return rows, lens
