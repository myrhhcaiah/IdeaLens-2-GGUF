"""Score a text with IdeaLens 2: did a human or an AI supply the ideas, and the prose?

  python idealens.py score article.txt --model mini --llama-cpp http://127.0.0.1:8080
  python idealens.py score article.txt --model mini --koboldcpp http://127.0.0.1:5001
  python idealens.py score article.txt --model mini --explain
  python idealens.py score article.txt --model mini --mode cautious
"""
import argparse, json, math, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
MODES = ("catch_more", "default", "cautious")
HEADER = [200001, 200004]  # <|message_model|><|content_text|>
MAX_REPLY = 5600
STOP_TOKENS = [200006, 200010, 199999]  # <|content_model_end_sampling|>, <|end_message|>, <|endoftext|>
STOP_STRINGS = ["<|content_model_end_sampling|>", "<|end_message|>", "<|endoftext|>"]


def load_config(name):
    return json.loads((HERE / "models" / f"{name}.json").read_text(encoding="utf-8"))


def letter_ids(cfg):
    t = cfg["letter_tokens"]
    return [[t[k]["H"], t[k]["A"]] for k in ("first", "second")]


class LocalInkling2Renderer:
    """Drop-in replacement for tml_renderers.renderers.Inkling2 on Windows (uses HF tokenizers)."""

    ROLE_TOKENS = {"user": 200000, "model": 200001, "system": 200002, "tool": 200003}
    CONTENT_TEXT = 200004
    END_MESSAGE = 200010

    def __init__(self, effort, base_model, tokenizer_path=None):
        from tokenizers import Tokenizer
        if tokenizer_path is None:
            from huggingface_hub import hf_hub_download
            tokenizer_path = hf_hub_download(base_model, "tokenizer.json")
        tok = Tokenizer.from_file(str(tokenizer_path))
        # tokenizers >= 1.0 splits builder and runtime APIs; < 1.0 returns a ready tokenizer.
        self._tok = tok.compile() if hasattr(tok, "compile") else tok
        self.effort = effort
        self.tokenizer = SimpleNamespace(
            decode=lambda ids, skip_special_tokens=False: self._tok.decode(
                list(ids), skip_special_tokens=skip_special_tokens
            )
        )

    def _encode_plain(self, text):
        # Encode literal "<|...|>" strings as ordinary text, never as control tokens.
        try:
            return self._tok.encode(
                text, add_special_tokens=False, encode_special_tokens=True
            ).ids
        except TypeError:
            pass
        # tokenizers < 1.0 has no encode_special_tokens flag: fall back to
        # splitting any literal special-token-looking strings character-wise.
        parts = re.split(r"(<\|[^|]+\|>)", text)
        ids = []
        for p in parts:
            if not p:
                continue
            if p.startswith("<|") and p.endswith("|>") and self._tok.token_to_id(p) is not None:
                for ch in p:
                    ids.extend(self._tok.encode(ch, add_special_tokens=False).ids)
            else:
                ids.extend(self._tok.encode(p, add_special_tokens=False).ids)
        return ids

    def render_for_completion(self, messages):
        # Match chat_template.jinja: any leading system messages come first; the
        # thinking-effort system block is inserted just before the first non-system
        # message (or at the end if all messages are system messages).
        eff = "0" if self.effort == 0 or self.effort == 0.0 else str(self.effort)
        effort_block = [
            self.ROLE_TOKENS["system"],
            self.CONTENT_TEXT,
            *self._encode_plain(f"Thinking effort level: {eff}"),
            self.END_MESSAGE,
        ]
        tokens = []
        effort_emitted = False
        for m in messages:
            kind = m.author.kind.value if hasattr(m.author.kind, "value") else str(m.author.kind).lower()
            if not effort_emitted and kind != "system":
                tokens.extend(effort_block)
                effort_emitted = True
            role = self.ROLE_TOKENS[kind]
            text = m.content.text if hasattr(m.content, "text") else str(m.content)
            tokens.extend([role, self.CONTENT_TEXT, *self._encode_plain(text), self.END_MESSAGE])
        if not effort_emitted:
            tokens.extend(effort_block)
        return [SimpleNamespace(span=SimpleNamespace(tokens=tokens))], None

    def stop(self):
        return list(STOP_TOKENS)


def renderer(cfg, tokenizer_path=None):
    if tokenizer_path is None:
        try:
            from tml_renderers.renderers import Inkling2
            return Inkling2(cfg["thinking_effort"])
        except ImportError:
            pass
    return LocalInkling2Renderer(cfg["thinking_effort"], cfg["base_model"], tokenizer_path)


def _make_messages(system_text, user_text):
    try:
        from tml_renderers import chat
        return [
            chat.Message(chat.Text(system_text), chat.Author(chat.AuthorKind.System)),
            chat.Message(chat.Text(user_text), chat.Author(chat.AuthorKind.User)),
        ]
    except ImportError:
        return [
            SimpleNamespace(author=SimpleNamespace(kind="system"), content=SimpleNamespace(text=system_text)),
            SimpleNamespace(author=SimpleNamespace(kind="user"), content=SimpleNamespace(text=user_text)),
        ]


def prompt_ids(cfg, text, r=None):
    """Token ids of the prompt the model was trained on."""
    if not text.strip():
        raise ValueError("The document is empty.")
    messages = _make_messages(cfg["system"], cfg["user_template"].replace("{doc}", text))
    spans, _ = (r or renderer(cfg)).render_for_completion(messages)
    ids = [i for s in spans for i in s.span.tokens] + HEADER
    if len(ids) + MAX_REPLY >= cfg["max_tokens"]:
        raise ValueError("The document is too long for the model.")
    return ids


def share(logp):
    """P(A) from the log probabilities of H and A."""
    h, a = logp
    return 1 / (1 + math.exp(min(700.0, h - a)))


def combine(first, second_if_h, second_if_a):
    """Each argument is [log p(H), log p(A)]. The prose score averages over both possible ideas letters."""
    ideas = share(first)
    return {"ideas": ideas, "prose": (1 - ideas) * share(second_if_h) + ideas * share(second_if_a)}


def thresholds(cfg, axis, words):
    short, long = cfg["threshold_words"]["short"], cfg["threshold_words"]["long"]
    w = min(1.0, max(0.0, (long - words) / (long - short)))
    return {label: round(w * t["short"] + (1 - w) * t["long"], 6) for label, t in cfg["thresholds"][axis].items()}


def labels(scores, cfg, words):
    out = {}
    for axis, p in scores.items():
        lines = thresholds(cfg, axis, words)
        out[axis] = {"p_ai": p, "label": ["human", *(k for k, t in lines.items() if p >= t)][-1], "thresholds": lines}
    return out


def flags(scores, cfg, mode="default"):
    out = {}
    for axis, p in scores.items():
        cuts = cfg["cutoffs"][axis]
        out[axis] = {"p_ai": p, "ai": p >= cuts[mode], "cutoff": cuts[mode], "flags": {m: p >= cuts[m] for m in MODES}}
    return out


def _parse_explanation_items(body):
    """Parse numbered evidence items (label, strength, title, quotes, why) from a section."""
    main = re.split(r"(?ms)^[ \t]*DECISIVE:", body, maxsplit=1)[0]
    headers = list(re.finditer(r"(?m)^[ \t]*\d+[.)][ \t]+(.*)$", main))
    items = []
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(main)
        block = main[m.end():end]
        header = m.group(1).strip()
        hm = re.match(r"(?i)^(ai|human)\b(?:[ \t]*\(([^)]*)\))?[ \t]*[-:]?[ \t]*(.*)$", header)
        if hm:
            label, strength, title = hm.group(1).lower(), (hm.group(2) or "").strip().lower(), hm.group(3).strip()
        else:
            label, strength, title = "", "", header
        quotes = re.findall(r'(?im)^[ \t]*QUOTE:[ \t]*"(.+)"[ \t]*$', block)
        why = re.search(r"(?ims)^[ \t]*WHY:[ \t]*(.*)\Z", block)
        items.append({
            "label": label,
            "strength": strength,
            "title": title,
            "quotes": quotes,
            "why": why.group(1).strip() if why else "",
        })
    return items


def parse_explanation(reply, text):
    reply = re.sub(r"(?:<\|\w+\|>\s*)+\Z", "", reply).strip()
    sections, parts = {}, re.split(r"(?m)^(IDEAS|PROSE)[ \t]*:?[ \t]*$", reply)
    for name, body in zip(parts[1::2], parts[2::2]):
        decisive = re.search(r"(?ms)^DECISIVE:[ \t]*(.*)\Z", body)
        quotes = re.findall(r'(?m)^QUOTE:[ \t]*"(.+)"[ \t]*$', body)
        sections[name.lower()] = {
            "decisive": decisive.group(1).strip() if decisive else "",
            "quotes": [{"text": q, "in_document": q in text} for q in quotes],
            "items": _parse_explanation_items(body),
        }
    return {"text": reply, "sections": sections}


class Tinker:
    def __init__(self, cfg, path):
        import tinker
        self.t, self.cfg = tinker, cfg
        self.client = tinker.ServiceClient().create_sampling_client(model_path=path)

    def _branch(self, prompt, i):
        import torch
        letters = letter_ids(self.cfg)
        ids = prompt + [letters[0][i], letters[1][0]]
        targets = torch.full((len(ids) - 1, 2), -1, dtype=torch.int64)
        targets[-2:] = torch.tensor(letters)
        return self.client.sample(
            prompt=self.t.types.ModelInput.from_ints(ids), num_samples=1,
            sampling_params=self.t.types.SamplingParams(max_tokens=1, temperature=0),
            include_prompt_logprobs=True, prompt_logprobs_last_n=2,
            target_prompt_logprobs=self.t.types.TensorData.from_torch_sparse(targets, pad_value=-1))

    def letters(self, prompt):
        a, b = (f.result().target_prompt_logprobs.to_torch()[-2:].tolist() for f in [self._branch(prompt, i) for i in (0, 1)])
        first = [(x + y) / 2 for x, y in zip(a[0], b[0])]
        return first, a[1], b[1]

    def reply(self, prompt, stop):
        r = self.client.sample(prompt=self.t.types.ModelInput.from_ints(prompt), num_samples=1,
                               sampling_params=self.t.types.SamplingParams(max_tokens=MAX_REPLY, temperature=0, stop=stop))
        return list(r.result().sequences[0].tokens)


class SGLang:
    def __init__(self, cfg, url, lora="idealens"):
        self.cfg, self.url, self.lora = cfg, url.rstrip("/"), lora

    def _post(self, ids, params, **kw):
        import requests
        r = requests.post(self.url + "/generate", timeout=600,
                          json={"input_ids": ids, "lora_path": self.lora, "sampling_params": params, **kw})
        r.raise_for_status()
        return r.json()

    def _next(self, ids, wanted):
        meta = self._post(ids, {"temperature": 0, "max_new_tokens": 1}, return_logprob=True, token_ids_logprob=wanted)["meta_info"]
        got = {int(e[1]): float(e[0]) for e in meta["output_token_ids_logprobs"][0]}
        return [got[w] for w in wanted]

    def letters(self, prompt):
        first, second = letter_ids(self.cfg)
        jobs = [(prompt, first), (prompt + [first[0]], second), (prompt + [first[1]], second)]
        with ThreadPoolExecutor(3) as ex:
            return tuple(ex.map(lambda j: self._next(*j), jobs))

    def reply(self, prompt, stop):
        return list(self._post(prompt, {"temperature": 0, "max_new_tokens": MAX_REPLY, "stop_token_ids": stop})["output_ids"])


class LlamaServer:
    """Runs on llama.cpp's llama-server (Windows/Linux CUDA), started with --lora <adapter>.gguf."""

    def __init__(self, cfg, url, n_probs=128):
        self.cfg, self.url, self.n_probs = cfg, url.rstrip("/"), n_probs

    def _post(self, payload):
        import requests
        r = requests.post(self.url + "/completion", timeout=600, json=payload)
        r.raise_for_status()
        return r.json()

    def _next(self, ids, wanted):
        resp = self._post({
            "prompt": ids,
            "n_predict": 1,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "n_probs": self.n_probs,
            "cache_prompt": True,
        })
        probs = resp["completion_probabilities"][0]["top_logprobs"]
        got = {int(e["id"]): float(e["logprob"]) for e in probs if "id" in e}
        floor_lp = min((float(e["logprob"]) for e in probs), default=-50.0) - 20.0
        if not any(w in got for w in wanted):
            raise RuntimeError(f"Neither target token {wanted} appeared in llama-server top {self.n_probs} logprobs.")
        return [got.get(w, floor_lp) for w in wanted]

    def letters(self, prompt):
        first, second = letter_ids(self.cfg)
        # Run sequentially so cache_prompt=True reuses the full document KV prefix on branches 2 & 3
        return (
            self._next(prompt, first),
            self._next(prompt + [first[0]], second),
            self._next(prompt + [first[1]], second),
        )

    def reply(self, prompt, stop):
        resp = self._post({
            "prompt": prompt,
            "n_predict": MAX_REPLY,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "stop": STOP_STRINGS,
            "return_tokens": True,
            "cache_prompt": True,
        })
        if "tokens" in resp:
            return list(resp["tokens"])
        return resp["content"]


class KoboldCpp:
    """Runs on KoboldCpp (1.125+ / 1.127.1+) started with --lora <adapter>.gguf.

    Caveat: KoboldCpp only accepts string prompts and caps logprobs at top 10 raw logits.
    """

    def __init__(self, cfg, url, renderer_obj):
        self.cfg, self.url, self.renderer = cfg, url.rstrip("/"), renderer_obj

    def _post(self, path, payload):
        import requests
        r = requests.post(self.url + path, timeout=600, json=payload)
        r.raise_for_status()
        return r.json()

    def _get(self, path):
        import requests
        r = requests.get(self.url + path, timeout=600)
        r.raise_for_status()
        return r.json()

    def _prompt_str(self, ids):
        text = self.renderer.tokenizer.decode(ids, skip_special_tokens=False)
        got_ids = self._post("/api/extra/tokenize", {"prompt": text}).get("ids")
        if got_ids is not None and list(got_ids) != list(ids):
            raise RuntimeError(
                "KoboldCpp tokenized the prompt string differently from Inkling 2's expected token IDs "
                f"(len {len(got_ids)} vs {len(ids)}). Use --llama-cpp for exact token-ID prompts."
            )
        return text

    @staticmethod
    def _extract_top_logprobs(data) -> dict[str, float]:
        # Handle KoboldCpp's /api/v1/generate logprobs or /api/extra/last_logprobs formats
        if isinstance(data, dict) and "logprobs" in data:
            data = data["logprobs"]
        if isinstance(data, dict) and isinstance(data.get("content"), list) and data["content"]:
            top = data["content"][0].get("top_logprobs", [])
            return {str(e["token"]): float(e["logprob"]) for e in top if "token" in e and "logprob" in e}
        if isinstance(data, dict) and isinstance(data.get("top_logprobs"), list) and data["top_logprobs"]:
            first = data["top_logprobs"][0]
            if isinstance(first, dict):
                return {str(k): float(v) for k, v in first.items()}
            if isinstance(first, list):
                return {str(e["token"]): float(e["logprob"]) for e in first if "token" in e and "logprob" in e}
        if isinstance(data, list) and data and isinstance(data[0], dict):
            if "top_logprobs" in data[0]:
                return {str(e["token"]): float(e["logprob"]) for e in data[0]["top_logprobs"]}
        raise RuntimeError(f"Unrecognized KoboldCpp logprobs structure: {str(data)[:300]}")

    def _next(self, ids, wanted_strs):
        prompt_str = self._prompt_str(ids)
        resp = self._post("/api/v1/generate", {
            "prompt": prompt_str,
            "max_context_length": self.cfg["max_tokens"],
            "max_length": 1,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "typical": 1.0,
            "tfs": 1.0,
            "rep_pen": 1.0,
            "presence_penalty": 0.0,
            "dry_multiplier": 0.0,
            "nsigma": 0.0,
            "smoothing_factor": 0.0,
            "sampler_order": [6, 0, 1, 3, 4, 2, 5],
            "use_default_badwordsids": False,
            "bypass_eos": True,
            "render_special": True,
            "logprobs": True,
            "quiet": True,
        })
        lp_data = resp["results"][0].get("logprobs")
        if not lp_data:
            lp_data = self._get("/api/extra/last_logprobs")
        got = self._extract_top_logprobs(lp_data)
        if not any(s in got for s in wanted_strs):
            raise RuntimeError(
                f"Neither {wanted_strs} appeared in KoboldCpp's top-10 logprobs: {list(got.keys())}"
            )
        min_lp = min(got.values())
        if any(s not in got for s in wanted_strs):
            print(
                f"Warning: {[s for s in wanted_strs if s not in got]} fell outside KoboldCpp's top-10 logprob cap; "
                f"bounding with tail <= {min_lp:.3f}.",
                file=sys.stderr,
            )
        return [got.get(s, min_lp - 1e-6) for s in wanted_strs]

    def letters(self, prompt):
        first, _ = letter_ids(self.cfg)
        # Sequential because /api/extra/last_logprobs is global per server and FastForward reuses prefix
        return (
            self._next(prompt, ["H", "A"]),
            self._next(prompt + [first[0]], [" H", " A"]),
            self._next(prompt + [first[1]], [" H", " A"]),
        )

    def reply(self, prompt, stop):
        resp = self._post("/api/v1/generate", {
            "prompt": self._prompt_str(prompt),
            "max_context_length": self.cfg["max_tokens"],
            "max_length": MAX_REPLY,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "rep_pen": 1.0,
            "stop_sequence": STOP_STRINGS,
            "trim_stop": True,
            "use_default_badwordsids": False,
            "render_special": True,
            "quiet": True,
        })
        return resp["results"][0]["text"]


class Detector:
    def __init__(self, cfg, backend, renderer_obj=None):
        self.cfg, self.backend = cfg, backend
        self.renderer = renderer_obj or renderer(cfg)

    def score(self, text, mode=None):
        if mode and "thresholds" in self.cfg:
            raise ValueError("IdeaLens 2 has no modes. They are only for IdeaLens 2 Mini.")
        scores = combine(*self.backend.letters(prompt_ids(self.cfg, text, self.renderer)))
        return labels(scores, self.cfg, len(text.split())) if "thresholds" in self.cfg else flags(scores, self.cfg, mode or "default")

    def explain(self, text):
        out = self.backend.reply(prompt_ids(self.cfg, text, self.renderer), list(self.renderer.stop()))
        reply_text = out if isinstance(out, str) else self.renderer.tokenizer.decode(out)
        return parse_explanation(reply_text, text)


def saved_path(name):
    return Path(f"idealens-{name}.tinker.json")


def import_adapter(cfg, folder=None, base_model=None, ttl=None):
    import tinker
    from huggingface_hub import snapshot_download
    folder = Path(folder or snapshot_download(cfg["adapter"], allow_patterns=["adapter_*"]))
    rest, base = tinker.RestClient(), base_model or cfg["tinker_base_model"]
    lora = tinker.types.LoraConfig(rank=cfg["lora_rank"], train_attn=True, train_mlp=True, train_unembed=True)
    upload = rest.external_weights_upload_start(base_model=base, lora_config=lora).result()
    for name, target in upload.urls.items():
        print("uploading", name, file=sys.stderr)
        target.upload(folder / name)
    weights = rest.external_weights_upload_finish(upload.upload_id).result().tinker_path
    service = tinker.ServiceClient()
    status = "errored"
    try:
        client = service.create_training_client_from_state(weights)
        path = client.save_weights_for_sampler(f"idealens-{cfg['name']}", ttl_seconds=ttl).result().path
        status = "success"
    finally:
        service.close(status).result()
        rest.delete_checkpoint_from_tinker_path(weights).result()
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="copy the adapter from Hugging Face into your Tinker account")
    imp.add_argument("--folder", help="use an adapter already on disk")
    imp.add_argument("--base-model", help="Tinker model ID to load the adapter on")
    imp.add_argument("--ttl", type=int, help="delete the Tinker copy after this many seconds (default: keep it)")
    sc = sub.add_parser("score", help="score a UTF-8 text file ('-' reads standard input)")
    sc.add_argument("file")
    where = sc.add_mutually_exclusive_group()
    where.add_argument("--sglang", metavar="URL", help="score on an SGLang server")
    where.add_argument("--llama-cpp", metavar="URL", help="score on llama-server (recommended on Windows)")
    where.add_argument("--koboldcpp", metavar="URL", help="score on KoboldCpp")
    where.add_argument("--tinker", metavar="PATH", help="sampler path on Tinker")
    sc.add_argument("--tokenizer", help="local tokenizer.json path (otherwise downloaded from HF)")
    sc.add_argument("--mode", choices=MODES, help="Mini only: catch_more, default, or cautious")
    sc.add_argument("--explain", action="store_true", help="also generate the evidence behind the call")
    for p in (imp, sc):
        p.add_argument("--model", choices=("mini", "small"), default="mini")
    a = ap.parse_args()
    cfg = load_config(a.model)
    if a.command == "import":
        path = import_adapter(cfg, a.folder, a.base_model, a.ttl)
        saved_path(a.model).write_text(json.dumps({"sampler": path}, indent=1) + "\n")
        print(path)
        return
    if a.mode and "thresholds" in cfg:
        sys.exit("--mode is only for IdeaLens 2 Mini. IdeaLens 2 gives labels instead.")
    text = sys.stdin.read() if a.file == "-" else Path(a.file).read_text(encoding="utf-8")
    r = renderer(cfg, a.tokenizer)
    if a.sglang:
        backend = SGLang(cfg, a.sglang)
    elif a.llama_cpp:
        backend = LlamaServer(cfg, a.llama_cpp)
    elif a.koboldcpp:
        backend = KoboldCpp(cfg, a.koboldcpp, r)
    else:
        if not a.tinker and not saved_path(a.model).exists():
            sys.exit(f"Run `python idealens.py import --model {a.model}` first, or pass --llama-cpp / --koboldcpp / --tinker / --sglang.")
        backend = Tinker(cfg, a.tinker or json.loads(saved_path(a.model).read_text())["sampler"])
    d = Detector(cfg, backend, r)
    out = d.score(text, a.mode)
    if a.explain:
        out["explanation"] = d.explain(text)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()