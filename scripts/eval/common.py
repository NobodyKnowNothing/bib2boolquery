"""Shared helpers of the benchmarks: load models by registry name or from NAME=DIR."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import bib2boolsearch as B  # noqa: E402,F401


def load_model(arg):
    """`name` (a registry model: checkout, cache or download, SHA-256 checked) or `NAME=DIR`
    (any directory with tokenizer.json + model.safetensors, unpinned)."""
    if "=" not in arg:
        return B.load_models([arg], B.default_cache_dir())[0]
    name, d = arg.split("=", 1)
    with open(os.path.join(d, "tokenizer.json"), "rb") as fh:
        tok = fh.read()
    with open(os.path.join(d, "model.safetensors"), "rb") as fh:
        st = fh.read()
    spec = {"name": name, "repo": d, "revision": "local", "role": name, "license": "",
            "files": {"tokenizer.json": B.sha256_hex(tok), "model.safetensors": B.sha256_hex(st)}}
    return B.StaticModel(spec, tok, st)
