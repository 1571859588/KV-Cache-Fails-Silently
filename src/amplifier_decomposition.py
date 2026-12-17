"""Amplifier decomposition: is the 214x layer-0 gain a circuit property
or a calibration artifact of DC-dominated key statistics?

Arms (keys-only, layers 0 and 7 of the cliff model, probe NLL):
  noise_total_l{j} : sigma = 0.05 * RMS_total   (dose-response setting)
  noise_ac_l{j}    : sigma = 0.05 * RMS_AC (DC-centered calibration)
  fp8_l{j}         : e4m3 quantization of keys (native cliff / benign)
  fp8_dc_l7        : add per-channel DC with DC/AC = 20 (L0's ratio)
                     to layer 7, then e4m3  -> is DC dominance sufficient?
  fp8_centered_l0  : remove L0 DC (alpha=0), then e4m3 -> benign ref
  fp8_nudged_l0    : DC * 0.99, then e4m3   -> lattice-repair reference

Diagnostics per layer: RMS_total, RMS_DC, RMS_AC, DC/AC.
Decision table:
  - if noise_ac_l0 ~ unity while noise_total_l0 ~ 200x:
      the noise amplifier is a calibration artifact (DC/AC story).
  - if fp8_dc_l7 cliffs like fp8_l0:
      DC dominance is sufficient for FP8 damage (screen factor 2 is
      a proxy for cache DC/AC).
  - if fp8_dc_l7 stays benign:
      an additional circuit/structure property is required.
"""
import argparse, copy, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def k4(layer, model):
    k = layer.keys
    if k.dim() == 4:
        return k.permute(0, 2, 1, 3)          # (B, T, H, D)
    nkv = model.config.num_key_value_heads
    return k.view(*k.shape[:2], nkv, -1)


def set_k4(layer, t, model):
    k = layer.keys
    layer.keys.copy_(t.permute(0, 2, 1, 3) if k.dim() == 4
                     else t.reshape(k.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", type=float, default=5e-2)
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
    print("ROW", json.dumps({"arm": "clean", "nll": round(nll0, 4)}),
          flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps({"arm": "clean", "nll": round(nll0, 4)}) + "\n")

    # per-layer diagnostics
    with torch.inference_mode():
        pkv = copy.deepcopy(clean)
        for li in (0, 7):
            k = k4(pkv.layers[li], model).float()
            mu = k.mean(dim=1, keepdim=True)
            ac = k - mu
            rms_t = k.std().item()
            rms_d = mu.std().item()
            rms_a = ac.std().item()
            row = {"arm": "diag", "layer": li, "rms_total": round(rms_t, 3),
                   "rms_dc": round(rms_d, 3), "rms_ac": round(rms_a, 3),
                   "dc_over_ac": round(rms_d / max(rms_a, 1e-9), 1)}
            print("ROW", json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")

    def probe(transform, seed=0):
        torch.manual_seed(seed)
        with torch.inference_mode():
            pkv = copy.deepcopy(clean)
            transform(pkv)
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
        lg = o2.logits[:, :-1, :].float()
        return F.cross_entropy(
            lg.reshape(-1, lg.size(-1)), ids2[:, 1:].reshape(-1)).item()

    def noise_arm(li, calib):
        def t(pkv):
            layer = pkv.layers[li]
            k = k4(layer, model).float()
            mu = k.mean(dim=1, keepdim=True)
            ac = k - mu
            sigma = (k.std() if calib == "total" else ac.std()).item()
            kn = (mu + ac + a.eps * sigma *
                  torch.randn_like(ac)).to(ac.dtype)
            set_k4(layer, kn, model)
        return t

    def fp8_arm(li, dc_scale=1.0, synth_dc=False, seed=0):
        def t(pkv):
            layer = pkv.layers[li]
            k = k4(layer, model).float()
            mu = k.mean(dim=1, keepdim=True)
            ac = k - mu
            if synth_dc:
                torch.manual_seed(seed)
                rms_a = ac.std(dim=1, keepdim=True)      # per channel
                c = 20.0 * rms_a * torch.randn(
                    1, 1, mu.size(2), mu.size(3), device=k.device)
                k = k + c
                mu = mu + c
            kq = (dc_scale * mu + ac).to(torch.float8_e4m3fn).float()
            set_k4(layer, kq.to(ac.dtype), model)
        return t

    arms = [
        ("noise_total_l0", noise_arm(0, "total")),
        ("noise_total_l7", noise_arm(7, "total")),
        ("noise_ac_l0", noise_arm(0, "ac")),
        ("noise_ac_l7", noise_arm(7, "ac")),
        ("fp8_l0", fp8_arm(0)),
        ("fp8_l7", fp8_arm(7)),
        ("fp8_dc20_l7", fp8_arm(7, synth_dc=True)),
        ("fp8_centered_l0", fp8_arm(0, dc_scale=0.0)),
        ("fp8_nudged_l0", fp8_arm(0, dc_scale=0.99)),
    ]
    for name, t in arms:
        nll = probe(t)
        row = {"arm": name, "nll": round(nll, 4),
               "ppl": round(math.exp(min(nll, 20)), 2),
               "gap": round(nll - nll0, 4)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
