"""Gate for v5/data/tokenizer_p1536.py (the byte table of the frozen tokenizer). CPU. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_tokenizer_p1536_bytes.py
The first tests need no file; the last one needs the frozen tokenizer.json (set V5_TOKENIZER) and is skipped without it."""
import os, sys, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.data import tokenizer_p1536 as tk


def test_byte_to_unicode_is_a_bijection_on_256_bytes():
    m = tk._bytes_to_unicode()
    assert sorted(m) == list(range(256)) and len(set(m.values())) == 256
    assert all(m[b] == chr(b) for b in range(ord("!"), ord("~") + 1))        # printable ASCII maps to itself


def test_constants():
    assert tk.VOCAB == 131072 and 0 <= tk.EOS < tk.VOCAB and len(tk.P1536_SHA256) == 64


def test_wrong_file_is_refused(tmp_path):
    p = tmp_path / "tokenizer.json"; p.write_text("{}")
    with pytest.raises(ValueError, match="not the frozen p1536"):
        tk.token_bytes(str(p))


@pytest.mark.skipif(not (os.environ.get("V5_TOKENIZER") and os.path.exists(os.environ["V5_TOKENIZER"])), reason="V5_TOKENIZER not set")
def test_table_of_the_frozen_tokenizer():
    tb = tk.token_bytes()
    assert len(tb) == tk.VOCAB and min(len(b) for b in tb) >= 1
    rows, lens = tk.kas_rows()
    assert rows.shape[0] == tk.VOCAB and int(lens.max()) <= rows.shape[1] and all(bytes(rows[i, :lens[i]]) == tb[i] for i in range(0, tk.VOCAB, 997))


# ---- added in the Team 3 review: the cases above do not cover (synthetic file, no download needed) ----
import json, subprocess, hashlib
import numpy as np


def _fake(tmp_path, edit=None):
    """A tokenizer.json with p1536's shape: 131,072 ByteLevel vocab strings, 356 special tokens, EOS at 130822."""
    vocab = {str(i): i for i in range(tk.VOCAB)}
    ids = [i for i in range(tk.VOCAB - 1, -1, -1) if i != tk.EOS][:tk.N_SPECIAL - 1]          # the top ids, EOS's slot left for EOS
    added = [{"id": i, "content": f"<|s{k}|>", "special": True} for k, i in enumerate(ids)]
    added.append({"id": tk.EOS, "content": tk.EOS_TEXT, "special": True})
    for a in added: vocab.pop(str(a["id"])); vocab[a["content"]] = a["id"]          # as in p1536: every special token is also a vocab entry
    t = {"model": {"vocab": vocab}, "added_tokens": added}
    if edit: edit(t)
    p = tmp_path / "tokenizer.json"; p.write_text(json.dumps(t, ensure_ascii=False))
    return str(p)


def test_fake_file_loads_and_the_largest_id_is_filled(tmp_path):
    tb = tk.token_bytes(_fake(tmp_path), verify=False)
    assert len(tb) == tk.VOCAB and tb[tk.EOS] == b"<|endoftext|>" and tb[tk.VOCAB - 1] == b"<|s0|>" and tb[7] == b"7"


@pytest.mark.parametrize("edit, msg", [
    (lambda t: t["model"]["vocab"].update({"x": tk.VOCAB}), "outside 0..131071"),
    (lambda t: t["model"]["vocab"].update({"x": -1}), "outside 0..131071"),
    (lambda t: t["model"]["vocab"].update({"x": 5}), "appears twice"),
    (lambda t: t["model"]["vocab"].update({" a": 0}) or t["model"]["vocab"].pop("0"), "outside the ByteLevel table"),
    (lambda t: t["model"]["vocab"].pop("9"), "ids without a token"),
    (lambda t: t["added_tokens"][-1].update(content="</s>") or t["model"]["vocab"].update({"</s>": t["model"]["vocab"].pop(tk.EOS_TEXT)}), "EOS must be"),
    (lambda t: t["added_tokens"][0].update(special=False), "355 special tokens"),
    (lambda t: t["added_tokens"][1].update(content="<|other|>"), "differs from model.vocab"),
])
def test_bad_files_give_a_named_error_not_a_bare_index_or_key_error(tmp_path, edit, msg):
    with pytest.raises(ValueError, match=msg):
        tk.token_bytes(_fake(tmp_path, edit), verify=False)


def test_default_path_is_read_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_TOKENIZER", _fake(tmp_path))                  # set AFTER import: was ignored before the fix
    with pytest.raises(ValueError, match="not the frozen p1536"):
        tk.token_bytes()
    assert len(tk.token_bytes(verify=False)) == tk.VOCAB


def test_no_path_set_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("V5_TOKENIZER", raising=False); monkeypatch.delenv("V5_LAB", raising=False)
    with pytest.raises(FileNotFoundError, match="V5_TOKENIZER"):           # was: open('$V5_LAB/inputs/...')
        tk.token_bytes()


def _loop_rows(tb):          # the original per-row loop, as the reference for the vectorised kas_rows
    P = max(len(b) for b in tb); rows = np.zeros((len(tb), P), dtype=np.uint8)
    for i, b in enumerate(tb): rows[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)
    return rows


def test_kas_rows_equals_the_row_loop_and_dtypes(tmp_path):
    p = _fake(tmp_path)
    rows, lens = tk.kas_rows(p, verify=False)
    tb = tk.token_bytes(p, verify=False)
    assert rows.dtype == np.uint8 and lens.dtype == np.int64 and rows.shape == (tk.VOCAB, int(lens.max()))
    assert np.array_equal(rows, _loop_rows(tb)) and lens.tolist() == [len(b) for b in tb]
    with pytest.raises(ValueError, match="more than KAS MAX_POS 3"):
        tk.kas_rows(p, max_pos=3, verify=False)


def test_a_second_process_builds_the_same_table(tmp_path):
    p = _fake(tmp_path)
    code = ("import hashlib,sys; sys.path.insert(0,'.'); from v5.data import tokenizer_p1536 as tk; r,l=tk.kas_rows(sys.argv[1],verify=False);"
            "print(hashlib.sha256(r.tobytes()+l.tobytes()).hexdigest())")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    other = subprocess.run([sys.executable, "-c", code, p], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    r, l = tk.kas_rows(p, verify=False)
    assert other == hashlib.sha256(r.tobytes() + l.tobytes()).hexdigest()


# ---- with the frozen file (set V5_TOKENIZER); the round trip also needs the `tokenizers` package ----
real = pytest.mark.skipif(not (os.environ.get("V5_TOKENIZER") and os.path.exists(os.environ["V5_TOKENIZER"])), reason="V5_TOKENIZER not set")


@real
def test_frozen_file_eos_specials_largest_id():
    with open(os.environ["V5_TOKENIZER"], encoding="utf-8") as f: t = json.load(f)
    tb = tk.token_bytes()
    assert tb[tk.EOS] == b"<|endoftext|>" and sum(a["special"] for a in t["added_tokens"]) == tk.N_SPECIAL
    last = {a["id"]: a["content"] for a in t["added_tokens"]}.get(tk.VOCAB - 1)
    assert last is not None and tb[tk.VOCAB - 1] == last.encode()
    rows, lens = tk.kas_rows()
    assert np.array_equal(rows, _loop_rows(tb)) and rows.shape == (tk.VOCAB, 32)      # longest p1536 token: 32 bytes = MAX_POS, no headroom


@real
def test_encode_then_bytes_gives_the_normalized_text():
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer.from_file(os.environ["V5_TOKENIZER"])
    tb = tk.token_bytes()
    texts = ["", "a", "Hello world", "def f(x):\n    return x**2\n", "नमस्ते दुनिया", "தமிழ்", "日本語", "😀", "  \n\t", "<|endoftext|>",
             "ന്‍", "á"]              # the last two are changed by the normalizer (chillu join, NFC)
    for s in texts:
        ids = tok.encode(s, add_special_tokens=False).ids
        assert b"".join(tb[i] for i in ids) == tok.normalizer.normalize_str(s).encode(), s
    assert tok.encode("", add_special_tokens=False).ids == [] and len(tok.encode("a", add_special_tokens=False).ids) == 1
    s = "ന്‍"
    assert sum(len(tb[i]) for i in tok.encode(s, add_special_tokens=False).ids) == 3 < len(s.encode())   # bytes counted are the normalized ones


@real
@pytest.mark.skipif(not os.environ.get("V5_SAMPLE_1PCT"), reason="V5_SAMPLE_1PCT (the unzipped sample-1pct-p1536-v1 folder) not set")
def test_table_rebuilds_every_document_of_sample_1pct():
    """The production check: TSAI's p1536 shards (brahmic_u32_v2: 256 uint32 header words, then tokens; idx = doc_count+1 offsets after the header).
    For every document the table's bytes equal tokenizers' decode, it ends in EOS, and no special id sits inside it."""
    tokenizers = pytest.importorskip("tokenizers")
    import glob
    tok = tokenizers.Tokenizer.from_file(os.environ["V5_TOKENIZER"])
    with open(os.environ["V5_TOKENIZER"], encoding="utf-8") as f: special = {a["id"] for a in json.load(f)["added_tokens"]}
    tb = tk.token_bytes(); docs = 0
    shards = sorted(glob.glob(os.path.join(os.environ["V5_SAMPLE_1PCT"], "shards", "*.json")))
    assert shards
    for j in shards:
        with open(j) as f: m = json.load(f)
        d = os.path.dirname(j); a = np.fromfile(os.path.join(d, m["payload_uri"]), dtype=np.uint32)
        assert m["tokenizer_sha256"] == tk.P1536_SHA256 and a[0] == 20261025 and int(a[2]) == m["token_count"]
        ids = a[256:]; idx = np.load(os.path.join(d, m["index_uri"]))
        assert len(ids) == m["token_count"] and len(idx) == m["doc_count"] + 1 and idx[-1] == len(ids) and int(ids.max()) < tk.VOCAB
        for s, e in zip(idx[:-1], idx[1:]):
            body = ids[s:e - 1]; docs += 1
            assert ids[e - 1] == tk.EOS and not any(int(i) in special for i in body), (m["shard_id"], int(s))
            assert b"".join(tb[int(i)] for i in body) == tok.decode(body.tolist(), skip_special_tokens=False).encode(), (m["shard_id"], int(s))
    assert docs == sum(json.load(open(j))["doc_count"] for j in shards)
