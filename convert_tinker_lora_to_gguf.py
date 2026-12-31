"""Convert a Tinker Inkling-2 LoRA adapter (e.g. ideadetector/IdeaLens-2-Mini) to GGUF LoRA format."""
import argparse
import json
import re
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import load_file

ATTN_MAP = {
    "wq_du": "attn_q",
    "wk_dv": "attn_k",
    "wv_dv": "attn_v",
    "wr_du": "attn_rel",
    "wo_ud": "attn_output",
    "gate_attn": "attn_gate",
}

LAYER_ATTN_RE = re.compile(r"^layers\.(\d+)\.attn\.(\w+)\.(lora_[AB])(?:\.weight)?$")
LAYER_EXP_RE = re.compile(r"^layers\.(\d+)\.mlp\.experts\.(w[123])\.(lora_[AB])(?:\.weight)?$")
LM_HEAD_RE = re.compile(r"^lm_head\.(lora_[AB])(?:\.weight)?$")


def strip_prefixes(key: str) -> str:
    for prefix in ("base_model.model.", "language_model.", "model."):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key


def read_base_gguf_info(path: Path) -> tuple[str, dict[str, tuple[int, ...]]]:
    reader = gguf.GGUFReader(str(path), "r")
    arch = "inkling2_loop"
    field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    if field is not None:
        arch = bytes(field.parts[-1]).decode("utf-8")
    shapes = {t.name: tuple(int(x) for x in t.shape) for t in reader.tensors}
    return arch, shapes


def to_numpy(tensor: torch.Tensor, outtype: str) -> np.ndarray:
    t = tensor.detach().cpu().contiguous()
    if outtype == "f16":
        return np.ascontiguousarray(t.to(torch.float16).numpy())
    if outtype == "f32":
        return np.ascontiguousarray(t.to(torch.float32).numpy())
    raise ValueError(f"Unsupported outtype: {outtype}")


def convert(folder: Path, outfile: Path, base_gguf: Path | None, arch: str, outtype: str) -> None:
    cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    for key in ("rank_pattern", "alpha_pattern"):
        if cfg.get(key):
            raise ValueError(f"Unsupported adapter_config.json {key}: {cfg[key]}")
    use_rslora = bool(cfg.get("use_rslora", False))
    if use_rslora:
        # llama.cpp scales by alpha / r, whereas rsLoRA scales by alpha / sqrt(r).
        alpha = alpha * (r ** 0.5)

    base_shapes: dict[str, tuple[int, ...]] | None = None
    if base_gguf is not None:
        arch, base_shapes = read_base_gguf_info(base_gguf)
        print(f"Base GGUF architecture: {arch} ({len(base_shapes)} tensors)", file=sys.stderr)

    raw = load_file(str(folder / "adapter_model.safetensors"), device="cpu")
    attn: dict[tuple[int, str, str], torch.Tensor] = {}
    experts: dict[tuple[int, str, str], torch.Tensor] = {}
    lm_head: dict[str, torch.Tensor] = {}
    unhandled: list[str] = []

    for orig_k, v in raw.items():
        k = strip_prefixes(orig_k)
        if m := LAYER_ATTN_RE.match(k):
            bid, mod, ab = int(m.group(1)), m.group(2), m.group(3)
            if mod not in ATTN_MAP:
                unhandled.append(orig_k)
            else:
                attn[(bid, mod, ab)] = v
        elif m := LAYER_EXP_RE.match(k):
            bid, wname, ab = int(m.group(1)), m.group(2), m.group(3)
            experts[(bid, wname, ab)] = v
        elif m := LM_HEAD_RE.match(k):
            lm_head[m.group(1)] = v
        else:
            unhandled.append(orig_k)

    if unhandled:
        raise ValueError(f"Unmapped adapter tensors ({len(unhandled)}): {unhandled[:10]}")

    needed_attn = {(bid, mod, ab) for bid in {k[0] for k in attn}
                   for mod in ATTN_MAP for ab in ("lora_A", "lora_B")}
    missing_attn = sorted(needed_attn - set(attn))
    if missing_attn:
        raise ValueError(f"Missing attention adapter tensors: {missing_attn[:10]}")
    needed_exp = {(bid, w, ab) for bid in {k[0] for k in experts}
                  for w in ("w1", "w2", "w3") for ab in ("lora_A", "lora_B")}
    missing_exp = sorted(needed_exp - set(experts))
    if missing_exp:
        raise ValueError(f"Missing expert adapter tensors: {missing_exp[:10]}")
    if lm_head and set(lm_head) != {"lora_A", "lora_B"}:
        raise ValueError(f"Incomplete lm_head adapter: have {sorted(lm_head)}")

    writer = gguf.GGUFWriter(str(outfile), arch)
    writer.add_type("adapter")
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)

    emitted: list[tuple[str, np.ndarray]] = []

    # 1. Attention projections
    for (bid, mod, ab), t in sorted(attn.items()):
        base_name = f"blk.{bid}.{ATTN_MAP[mod]}.weight"
        suffix = "lora_a" if ab == "lora_A" else "lora_b"
        emitted.append((f"{base_name}.{suffix}", to_numpy(t, outtype)))

    # 2. MoE experts (w1 + w3 -> ffn_gate_up_exps [gate; up], w2 -> ffn_down_exps)
    expert_layers = sorted({bid for bid, _, _ in experts})
    for bid in expert_layers:
        w1_a = experts[(bid, "w1", "lora_A")]  # [1, r, n_in]
        w3_a = experts[(bid, "w3", "lora_A")]  # [1, r, n_in]
        w1_b = experts[(bid, "w1", "lora_B")]  # [E, I, r]
        w3_b = experts[(bid, "w3", "lora_B")]  # [E, I, r]
        if w1_a.shape != (1, r, w1_a.shape[-1]) or w3_a.shape != w1_a.shape:
            raise ValueError(f"Layer {bid}: unexpected w1/w3 lora_A shapes {tuple(w1_a.shape)} / {tuple(w3_a.shape)}")
        if not torch.allclose(w1_a, w3_a, atol=1e-6):
            raise ValueError(f"Layer {bid}: w1.lora_A != w3.lora_A; cannot fuse to single rank-{r} LoRA")
        n_experts = w1_b.shape[0]
        if w1_b.shape != (n_experts, w1_b.shape[1], r) or w3_b.shape != w1_b.shape:
            raise ValueError(f"Layer {bid}: unexpected w1/w3 lora_B shapes {tuple(w1_b.shape)} / {tuple(w3_b.shape)}")
        if w2_a.shape != (n_experts, r, w1_b.shape[1]):
            raise ValueError(f"Layer {bid}: unexpected w2.lora_A shape {tuple(w2_a.shape)}")
        if w2_b.shape != (1, w1_a.shape[-1], r):
            raise ValueError(f"Layer {bid}: unexpected w2.lora_B shape {tuple(w2_b.shape)}")

        gate_up_a = w1_a.expand(n_experts, -1, -1) if w1_a.shape[0] == 1 else w1_a
        gate_up_b = torch.cat([w1_b, w3_b], dim=1)  # [E, 2*I, r] -> [gate; up]
        emitted.append((f"blk.{bid}.ffn_gate_up_exps.weight.lora_a", to_numpy(gate_up_a, outtype)))
        emitted.append((f"blk.{bid}.ffn_gate_up_exps.weight.lora_b", to_numpy(gate_up_b, outtype)))

        w2_a = experts[(bid, "w2", "lora_A")]  # [E, r, I]
        w2_b = experts[(bid, "w2", "lora_B")]  # [1, n_out, r]
        down_b = w2_b.expand(n_experts, -1, -1) if w2_b.shape[0] == 1 else w2_b
        emitted.append((f"blk.{bid}.ffn_down_exps.weight.lora_a", to_numpy(w2_a, outtype)))
        emitted.append((f"blk.{bid}.ffn_down_exps.weight.lora_b", to_numpy(down_b, outtype)))

    # 3. Output head (handle padded 201024 vs unpadded 200058 vocab in base GGUF)
    if lm_head:
        head_a = lm_head["lora_A"]  # [r, n_in]
        head_b = lm_head["lora_B"]  # [vocab, r]
        if base_shapes and "output.weight" in base_shapes:
            base_out_rows = base_shapes["output.weight"][1]
            if head_b.shape[0] > base_out_rows:
                print(f"Slicing output.weight.lora_b rows {head_b.shape[0]} -> {base_out_rows} to match base GGUF",
                      file=sys.stderr)
                head_b = head_b[:base_out_rows, :]
        emitted.append(("output.weight.lora_a", to_numpy(head_a, outtype)))
        emitted.append(("output.weight.lora_b", to_numpy(head_b, outtype)))

    # Validate every emitted tensor against base GGUF shapes if provided
    if base_shapes is not None:
        pairs: dict[str, dict[str, tuple[int, ...]]] = {}
        for name, arr in emitted:
            base_name, suffix = name.rsplit(".", 1)
            if base_name not in base_shapes:
                raise KeyError(f"Target tensor {base_name!r} not found in base GGUF")
            ne = tuple(reversed(arr.shape))
            bne = base_shapes[base_name]
            if suffix == "lora_a":
                ok = ne[0] == bne[0] and (len(ne) < 3 or (len(bne) == 3 and ne[2] == bne[2]))
            elif suffix == "lora_b":
                ok = ne[1] == bne[1] and (len(ne) < 3 or (len(bne) == 3 and ne[2] == bne[2]))
            else:
                raise ValueError(f"Unexpected suffix in {name}")
            if not ok:
                raise ValueError(f"Shape mismatch for {name}: adapter ne={ne} vs base ne={bne}")
            pairs.setdefault(base_name, {})[suffix] = ne
        for base_name, pair in pairs.items():
            if set(pair) != {"lora_a", "lora_b"}:
                raise ValueError(f"Missing lora_a/lora_b pair for {base_name}")
            if pair["lora_a"][1] != pair["lora_b"][0]:
                raise ValueError(f"Rank mismatch for {base_name}: {pair}")

    for name, arr in emitted:
        writer.add_tensor(name, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {len(emitted)} tensors ({outtype}) -> {outfile}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default="ideadetector/IdeaLens-2-Mini", help="Hugging Face repo ID")
    ap.add_argument("--folder", type=Path, help="Local adapter folder (skips HF download)")
    ap.add_argument("--base-gguf", type=Path, help="Base GGUF path to auto-detect arch and validate shapes")
    ap.add_argument("--arch", default="inkling2_loop", help="GGUF architecture if --base-gguf is omitted")
    ap.add_argument("--outtype", choices=("f16", "f32"), default="f16")
    ap.add_argument("--outfile", type=Path, default=Path("idealens-mini-f16.gguf"))
    a = ap.parse_args()

    folder = a.folder
    if folder is None:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(a.adapter, allow_patterns=["adapter_*"]))

    convert(folder, a.outfile, a.base_gguf, a.arch, a.outtype)


if __name__ == "__main__":
    main()