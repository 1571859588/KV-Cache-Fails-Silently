"""Layer-wise fake-quant probe for non-DC failures (e.g., BLOOM).

One layer's K/V cache is quantized at a time; all others remain BF16.
This distinguishes a layer-localized numerical cliff from a global one.
"""
import argparse, copy, json, math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def q(x):
    return x.to(torch.float8_e4m3fn).to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--text', default='wikitext_long.txt')
    ap.add_argument('--n1', type=int, default=1024)
    ap.add_argument('--n2', type=int, default=256)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(a.text).read() * 4, return_tensors='pt').input_ids[0]
    ids1 = ids[:a.n1].unsqueeze(0).cuda()
    ids2 = ids[a.n1:a.n1 + a.n2].unsqueeze(0).cuda()
    L = model.config.num_hidden_layers

    def nll(pkv):
        out = model(ids2, past_key_values=pkv, use_cache=False)
        lg = out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1))
        return F.cross_entropy(lg, ids2[:, 1:].reshape(-1)).item()

    with torch.inference_mode():
        clean = model(ids1, use_cache=True).past_key_values
        base = nll(copy.deepcopy(clean))
        rows = []
        for li in range(L):
            pkv = copy.deepcopy(clean)
            if hasattr(pkv, 'layers'):
                lay = pkv.layers[li]
                tensors = (lay.keys, lay.values)
            else:
                lay = pkv[li]
                tensors = (lay[0], lay[1])
            for t in tensors:
                if t is not None:
                    t.copy_(q(t))
            n = nll(pkv)
            row = {'model': a.model.rstrip('/').split('/')[-1],
                   'layer': li, 'nll': round(n, 4), 'base': round(base, 4),
                   'gap': round(n - base, 4)}
            rows.append(row)
            print('ROW', json.dumps(row), flush=True)
            with open(a.out, 'a') as f:
                f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
