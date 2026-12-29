"""Qwen3.5-9B, or a fine-tune of it, to the mix file on this PC: what pc/modal_qwen35_9b.py::convert does on Modal, without
an account and with little memory (each large matrix is read, quantized and written a few rows at a time).

  python convert_9b_local.py --src=<owner>/<model or folder> [--name=<name>] [--mse]
      -> models/<name>-mix.bin and .json, then the command of pc/convert_9b_q4s.py that makes the console's folder

--src is checked first (pc/checkpoint.py). A Hugging Face repository is read by byte ranges: nothing else is stored.
--mse takes, for the 4-bit matrices, the scale of least squared error (pc/q4.py quantize_q4_mse; same format, slower).
Without it the file is the same as Modal's, byte for byte (tests/convert_9b_local_test.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checkpoint import Checkpoint, CheckpointError, check  # noqa: E402
from q3 import interleave_q3, quantize_q3  # noqa: E402
from q4 import interleave_q4, quantize_q4, quantize_q4_mse  # noqa: E402

ROWS = 1024   # rows quantized at a time (a multiple of the tiles of both interleaved formats)
SIZE = {"BF16": 2, "F16": 2, "F32": 4}


def rows(ck, name):
    """A matrix as float32, 4 * ROWS rows at a time."""
    dtype, (n, cols) = ck.info(name)
    shard = ck.weight_map[name]
    base, header = ck.header(shard)
    start, step = base + header[name]["data_offsets"][0], cols * SIZE[dtype]
    for r in range(0, n, 4 * ROWS):
        raw = ck._get(shard, start + r * step, start + min(r + 4 * ROWS, n) * step)
        if dtype == "BF16":
            x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            x = np.frombuffer(raw, np.float16 if dtype == "F16" else np.float32).astype(np.float32)
        yield x.reshape(-1, cols)


def convert(ck, out_path, mse=False, say=print):
    """Writes out_path and its .json. Returns (bytes of the GPU part, bytes of the file)."""
    cfg, P, get = ck.text_config, ck.prefix, ck.tensor
    q4 = quantize_q4_mse if mse else quantize_q4
    index = {}
    with open(out_path, "wb") as out:
        def begin():
            out.write(bytes(-out.tell() % 256))
            return out.tell()

        def put_f32(key, a):
            at = begin()
            out.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())
            index[key] = dict(offset=at, size=out.tell() - at, n=int(np.size(a)))

        def put(key, parts, fmt="q4i"):   # the weights go out as they come, their scales after them
            at, scales, n = begin(), [], 0
            for part in parts:
                for r in range(0, len(part), ROWS):
                    w = np.ascontiguousarray(part[r:r + ROWS])
                    words, sc = interleave_q3(*quantize_q3(w)) if fmt == "q3i" else interleave_q4(*q4(w))
                    out.write(words)
                    scales.append(sc)
                    n += len(w)
            words = out.tell() - at
            out.write(b"".join(scales))
            index[key] = dict(offset=at, size=out.tell() - at, rows=n, cols=part.shape[1], scales=words, fmt=fmt)

        put_f32("final_norm", 1.0 + get(P + "norm.weight"))
        nh, hd = cfg["num_attention_heads"], cfg["head_dim"]
        for i, kind in enumerate(cfg["layer_types"]):
            p = f"{P}layers.{i}."
            put_f32(f"{i}.attn_norm", 1.0 + get(p + "input_layernorm.weight"))
            put_f32(f"{i}.mlp_norm", 1.0 + get(p + "post_attention_layernorm.weight"))
            if kind == "full_attention":
                a = p + "self_attn."
                put_f32(f"{i}.q_norm", 1.0 + get(a + "q_norm.weight"))
                put_f32(f"{i}.k_norm", 1.0 + get(a + "k_norm.weight"))
                qg = get(a + "q_proj.weight").reshape(nh, 2, hd, -1)          # per head: [query | gate]
                q, gate = qg[:, 0].reshape(nh * hd, -1), qg[:, 1].reshape(nh * hd, -1)
                put(f"{i}.wqkv", [np.concatenate([q, get(a + "k_proj.weight"), get(a + "v_proj.weight"), gate])])
                put(f"{i}.wo", [get(a + "o_proj.weight")])
            else:
                a = p + "linear_attn."
                put(f"{i}.w_in", [np.concatenate([get(a + f"in_proj_{k}.weight") for k in ("qkv", "z", "b", "a")])])
                put_f32(f"{i}.conv", get(a + "conv1d.weight").reshape(-1, cfg["linear_conv_kernel_dim"]))
                put_f32(f"{i}.A", -np.exp(get(a + "A_log")))
                put_f32(f"{i}.dt_bias", get(a + "dt_bias"))
                put_f32(f"{i}.gnorm", get(a + "norm.weight"))
                put(f"{i}.wout", [get(a + "out_proj.weight")])
            put(f"{i}.wgu", (get(p + f"mlp.{k}_proj.weight") for k in ("gate", "up")), "q3i")
            put(f"{i}.wdown", [get(p + "mlp.down_proj.weight")])
            say(f"layer {i} ({kind}) done, {out.tell() / 2**20:.0f} MiB")
        put("lm_head", rows(ck, "lm_head.weight"))
        out.write(bytes(-out.tell() % 4096))
        gpu_size, n = out.tell(), 0
        for w in rows(ck, P + "embed_tokens.weight"):   # one contiguous record per row: nibbles, then fp16 scales
            packed, d16 = q4(w)
            out.write(np.concatenate([packed, d16.view(np.uint8)], axis=1).tobytes())
            n += len(w)
        cols, size = w.shape[1], out.tell()
        index["embed"] = dict(offset=gpu_size, size=size - gpu_size, rows=n, cols=cols, scales=cols // 2,
                              rowbytes=cols // 2 + cols // 32 * 2, fmt="q4row")
    out_path.with_suffix(".json").write_text(json.dumps(dict(config=cfg, size=size, gpu_size=gpu_size, tensors=index,
                                                             checkpoint=ck.src), indent=1))
    return gpu_size, size


def main():
    args = dict(a[2:].partition("=")[::2] for a in sys.argv[1:] if a.startswith("--"))
    if not args.get("src"):
        sys.exit(__doc__)
    try:
        ck = Checkpoint(args["src"])
        check(ck)
    except CheckpointError as e:
        sys.exit(str(e))
    name = args.get("name") or Path(args["src"].split("@")[0]).name
    models = HERE.parent / "models"
    models.mkdir(exist_ok=True)
    mix, t0 = models / f"{name}-mix.bin", time.time()
    gpu_size, size = convert(ck, mix, "mse" in args, lambda s: print(s, flush=True))
    print(f"converted in {time.time() - t0:.0f} s: GPU part {gpu_size / 2**20:.1f} MiB, file {size / 2**20:.1f} MiB")
    print(f'Next: python "{HERE / "convert_9b_q4s.py"}" "--mix={mix}" "--out={models / name}"')


if __name__ == "__main__":
    main()
