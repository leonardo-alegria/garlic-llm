"""pc/convert_9b_local.py against pc/modal_qwen35_9b.py::convert_remote, on a small random checkpoint with one layer of each
kind, in BF16, F16 and F32: the two mix files and their indexes are the same, byte for byte. With --mse the layout is the
same and the error is not larger. Modal, safetensors and huggingface_hub are stand-ins here: only numpy is needed.

Run (from the repository's root): python tests/convert_9b_local_test.py
"""
import contextlib
import io
import json
import struct
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import checkpoint  # noqa: E402
import convert_9b_local as local  # noqa: E402

CFG = dict(num_hidden_layers=2, hidden_size=128, intermediate_size=1536, num_attention_heads=2, num_key_value_heads=1,
           head_dim=64, vocab_size=4480, linear_num_key_heads=2, linear_num_value_heads=32, linear_key_head_dim=32,
           linear_value_head_dim=4, linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"])


def write_checkpoint(folder, dtype):
    checkpoint.SHAPE, checkpoint.LAYER_TYPES = CFG, CFG["layer_types"]
    rng, header, data = np.random.default_rng(9), {}, b""
    for name, shape in checkpoint.expected("model.language_model.").items():
        x = rng.normal(0, 0.02, shape).astype(np.float32)
        raw = ((x.view(np.uint32) >> 16).astype(np.uint16) if dtype == "BF16" else
               x.astype(np.float16) if dtype == "F16" else x).tobytes()
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[len(data), len(data) + len(raw)])
        data += raw
    h = json.dumps(header).encode()
    (folder / "w.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + data)
    (folder / "config.json").write_text(json.dumps(dict(text_config=CFG)))
    (folder / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: "w.safetensors" for k in header})))


def modal_convert(src, out):
    """convert_remote as it is in the repository, writing to out instead of Modal's volume."""
    class Any:
        def __getattr__(self, _):
            return lambda *a, **k: self

    class App(Any):
        def function(self, *a, **k):
            return lambda f: f
        local_entrypoint = function

    class Tensor:
        def __init__(self, x):
            self.x = x
        float = lambda self: self
        numpy = lambda self: self.x

    ck = checkpoint.Checkpoint(src)
    stand_ins = dict(modal=types.SimpleNamespace(App=lambda *a, **k: App(), Image=Any(), Volume=Any()),
                     huggingface_hub=types.SimpleNamespace(snapshot_download=lambda *a, **k: str(src)),
                     safetensors=types.SimpleNamespace(safe_open=lambda *a: types.SimpleNamespace(
                         get_tensor=lambda n: Tensor(ck.tensor(n)))))
    sys.modules.update(stand_ins)
    code = (ROOT / "pc" / "modal_qwen35_9b.py").read_text(encoding="utf-8")
    assert code.count('Path("/cache/out")') == 1
    g = dict(__file__=str(ROOT / "pc" / "modal_qwen35_9b.py"), __name__="modal_side", OUT=out)
    exec(compile(code.replace('Path("/cache/out")', "OUT"), "modal_qwen35_9b.py", "exec"), g)
    with contextlib.redirect_stdout(io.StringIO()):
        return g["convert_remote"](str(src), ck.prefix, "small")


def main():
    for dtype in ("BF16", "F16", "F32"):
        with tempfile.TemporaryDirectory() as t:
            src, a, b = (Path(t) / k for k in ("src", "modal", "local"))
            for d in (src, a, b):
                d.mkdir()
            write_checkpoint(src, dtype)
            sizes = modal_convert(src, a)
            ck = checkpoint.Checkpoint(src)
            assert local.convert(ck, b / "small-mix.bin", say=lambda s: None) == tuple(sizes), dtype
            one, two = ((d / "small-mix.bin").read_bytes() for d in (a, b))
            assert one == two, f"{dtype}: the weights differ"
            meta = [json.loads((d / "small-mix.json").read_text()) for d in (a, b)]
            assert meta[0] == meta[1], f"{dtype}: the indexes differ"
            local.convert(ck, b / "mse-mix.bin", mse=True, say=lambda s: None)
            mse = json.loads((b / "mse-mix.json").read_text())
            assert mse == meta[0] and (b / "mse-mix.bin").read_bytes() != two, f"{dtype}: --mse"
            w = next(local.rows(ck, "lm_head.weight"))
            err = [float(((local_dequant(q, w) - w) ** 2).sum()) for q in (local.quantize_q4, local.quantize_q4_mse)]
            assert err[1] <= err[0], (dtype, err)
        print(f"{dtype}: same {len(one)} bytes and same index as Modal's; --mse error {err[1] / err[0]:.3f} of the default's")


def local_dequant(quantize, w):
    from q4 import dequantize_q4
    return dequantize_q4(*quantize(w))


if __name__ == "__main__":
    main()
