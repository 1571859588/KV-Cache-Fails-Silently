"""Generic full-FP8 ground-truth probe compatible with legacy tuple
DynamicCache (InternLM2 remote code). Soft-quantize the chunk-1
cache tensors in place, then evaluate chunk 2. Works for both
modern Cache objects (.layers[i].keys/.values) and legacy tuples
of (K, V) tensors."""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# InternLM2 remote code calls the removed DynamicCache.from_legacy_cache;
# restore it via the modern ddp_cache_data constructor.
if not hasattr(DynamicCache, "from_legacy_cache"):
    @classmethod
    def _from_legacy(cls, past_key_values):
        if past_key_values is None:
            return cls()
        return cls(ddp_cache_data=[
            (kv[0], kv[1]) for kv in past_key_values])
    DynamicCache.from_legacy_cache = _from_legacy

class _LegacyTuple(tuple):
    """tuple of (K,V) per layer that also answers get_seq_length(),
    so InternLM2 remote code can round-trip it into the next forward."""
    def get_seq_length(self, layer_idx=0):
        return self[0][0].shape[-2]

    def get_usable_length(self, *a, **kw):
        return self.get_seq_length()


if not hasattr(DynamicCache, "to_legacy_cache"):
    def _to_legacy(self):
        return _LegacyTuple((l.keys, l.values) for l in self.layers)
    DynamicCache.to_legacy_cache = _to_legacy

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256


def quantize_cache(pkv):
    n = 0
    # modern Cache
    if hasattr(pkv, "layers"):
        for layer in pkv.layers:
            for t in (layer.keys, layer.values):
                if t is not None:
                    t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
                    n += 1
        return n
    # legacy tuple/list cache: sequence of per-layer (K, V)
    if isinstance(pkv, (tuple, list)):
        for item in pkv:
            if isinstance(item, (tuple, list)):
                for t in item[:2]:
                    if torch.is_tensor(t):
                        t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
                        n += 1
        return n
    raise RuntimeError(f"unknown cache type: {type(pkv)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    extra = {"trust_remote_code": True} if a.trust_remote_code else {}
    tok = AutoTokenizer.from_pretrained(a.model, **extra)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, **extra).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[:N1].unsqueeze(0).cuda()
    ids2 = ids[N1:N1 + N2].unsqueeze(0).cuda()
    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        nq = quantize_cache(pkv) if a.kv == "fp8" else 0
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
    lg = o2.logits[:, :-1, :].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                          ids2[:, 1:].reshape(-1)).item()
    row = {"model": a.model.rstrip("/").split("/")[-1],
           "kv": a.kv, "nll": round(nll, 4),
           "ppl": round(math.exp(min(nll, 20)), 3),
           "n_quantized_tensors": nq, "protocol": "generic_cache_fakequant"}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
