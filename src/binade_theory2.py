"""Binade-interaction theory v2 — correct DC axes + ULP/AC statistics.

DC definition (matches the k_proj bias): per (head, channel) mean
over TOKENS. In the (B, T, H, D) view that is mean(dim=1).

Mechanistic hypothesis:
  The per-channel AC spread (max-min over tokens) is comparable to
  the e4m3 ULP at the DC magnitude. Then the quantizer preserves a
  *distorted remnant* of the content: some tokens round to the DC
  grid point, others cross one boundary — a bimodal distortion that
  corrupts retrieval. A coarser lattice (e5m2, 2x ULP) pushes the AC
  fully inside one grid cell: keys become constant per channel,
  attention degrades to (content-blind) uniform-ish weighting over an
  intact V path — LESS damage than a corrupted lookup.

Measured per (alpha, format):
  nll            : probe NLL with keys = alpha*mu + (k - mu), quantized
  dc_signed_err  : mean signed rel. error of Q(alpha*mu), per channel
  span_over_ulp  : median over channels of AC-span / ULP(DC)
  frac_erased    : fraction of channels with span < ULP (fully erased)
  frac_partial   : fraction with ULP <= span < 3*ULP (distortion band)
"""
import argparse, copy, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def k4(layer, model):
    k = layer.keys
    if k.dim() == 4:
        return k.permute(0, 2, 1, 3)   # -> (B, T, H, D)
    nkv = model.config.num_key_value_heads
    return k.view(*k.shape[:2], nkv, -1)


def set_k4(layer, t, model):
    k = layer.keys
    layer.keys.copy_(t.permute(0, 2, 1, 3) if k.dim() == 4
                     else t.reshape(k.shape))


def ulp_of(x, fmt):
    """ULP of the e4m3/e5m2 lattice at magnitude |x| (elementwise)."""
    if fmt == torch.float8_e4m3fn:
        m = 3
    elif fmt == torch.float8_e5m2:
        m = 2
    else:
        raise ValueError
    e = torch.floor(torch.log2(x.abs().clamp_min(1e-30)))
    return torch.pow(2.0, e - m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[:1024].unsqueeze(0).cuda()
    ids2 = ids[1024:1280].unsqueeze(0).cuda()

    with torch.inference_mode():
        clean = model(ids1, use_cache=True).past_key_values
        o2 = model(ids2, past_key_values=copy.deepcopy(clean),
                   use_cache=False)
    nll0 = F.cross_entropy(
        o2.logits[:, :-1, :].float().reshape(-1, o2.logits.size(-1)),
        ids2[:, 1:].reshape(-1)).item()
    print("ROW", json.dumps({"arm": "clean_bf16", "nll": round(nll0, 4)}),
          flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps({"arm": "clean_bf16", "nll": round(nll0, 4)})
                + "\n")

    alphas = ([0.0, 0.5] + [round(0.9 + 0.025 * i, 3) for i in range(33)]
              + [1.5, 2.0])
    fmts = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}

    for fname, fdt in fmts.items():
        for alpha in alphas:
            with torch.inference_mode():
                pkv = copy.deepcopy(clean)
                sgn, span_ulp, fr_er, fr_pa = [], [], [], []
                for layer in pkv.layers:
                    k = k4(layer, model).float()
                    mu = k.mean(dim=1, keepdim=True)      # DC over tokens
                    dc = alpha * mu
                    dcq = dc.to(fdt).float()
                    rel = (dcq - dc) / dc.abs().clamp_min(1e-30)
                    sgn.append(rel.mean().item())
                    u = ulp_of(dc, fdt)
                    ac = k - mu
                    span = (ac.max(dim=1, keepdim=True).values
                            - ac.min(dim=1, keepdim=True).values)
                    r = (span / u).flatten()
                    span_ulp.append(r.median().item())
                    fr_er.append((r < 1.0).float().mean().item())
                    fr_pa.append(((r >= 1.0) & (r < 3.0)).float()
                                 .mean().item())
                    kq = (dc + ac).to(fdt).float()
                    set_k4(layer, kq.to(k.dtype), model)
                o2 = model(ids2, past_key_values=pkv, use_cache=False)
            nll = F.cross_entropy(
                o2.logits[:, :-1, :].float()
                .reshape(-1, o2.logits.size(-1)),
                ids2[:, 1:].reshape(-1)).item()
            row = {"arm": f"{fname}_alpha_{alpha}", "fmt": fname,
                   "alpha": alpha, "nll": round(nll, 4),
                   "ppl": round(math.exp(min(nll, 20)), 2),
                   "dc_signed_err": round(sum(sgn) / len(sgn), 5),
                   "span_over_ulp": round(
                       sum(span_ulp) / len(span_ulp), 3),
                   "frac_erased": round(sum(fr_er) / len(fr_er), 4),
                   "frac_partial": round(sum(fr_pa) / len(fr_pa), 4)}
            print("ROW", json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
