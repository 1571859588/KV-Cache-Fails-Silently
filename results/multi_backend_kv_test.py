"""Multi-backend KV cache quantization comparison."""
import torch, json
import torch.nn.attention as tna
from torch.nn.functional import scaled_dot_product_attention as sdpa

def main():
    torch.manual_seed(42)
    device, dtype = "cuda", torch.bfloat16
    B, n_kv, n_q, T, D = 4, 4, 28, 1024, 128
    grp = n_q // n_kv

    dc = torch.randn(B, n_kv, 1, D, device=device) * 26.0
    ac = torch.randn(B, n_kv, T, D, device=device) * 0.8
    k = (dc + ac).to(dtype)
    v = torch.randn(B, n_kv, T, D, device=device).to(dtype)
    q = (torch.randn(B, n_q, 1, D, device=device) * 1.5).to(dtype)  # (B, H, 1, D)

    def gqa(x):
        # (B, n_kv, T, D) -> (B, n_q, T, D)
        return x.repeat_interleave(grp, dim=1)

    results = {}
    out_bf16 = sdpa(q, gqa(k), gqa(v))
    results["bf16_norm"] = float(out_bf16.float().norm())

    # FP8 symmetric
    k_fp8 = k.to(torch.float8_e4m3fn).to(dtype)
    out_fp8 = sdpa(q, gqa(k_fp8), gqa(v))
    results["fp8_sym_mse"] = float(((out_fp8.float() - out_bf16.float())**2).mean())

    # Per-channel zero-point
    zp = k.float().mean(dim=2, keepdim=True)
    centered = k.float() - zp
    s = centered.abs().max(dim=2, keepdim=True).values / 448.0
    k_zp = ((centered / s).to(torch.float8_e4m3fn).float() * s + zp).to(dtype)
    out_zp = sdpa(q, gqa(k_zp), gqa(v))
    results["fp8_zp_mse"] = float(((out_zp.float() - out_bf16.float())**2).mean())

    # Multi-backend (FP8 symmetric through different kernel implementations)
    k_gqa, v_gqa = gqa(k_fp8), gqa(v)
    for name, backend in [("math", tna.SDPBackend.MATH),
                           ("efficient", tna.SDPBackend.EFFICIENT_ATTENTION),
                           ("flash", tna.SDPBackend.FLASH_ATTENTION)]:
        try:
            with tna.sdpa_kernel(backend):
                out = sdpa(q, k_gqa, v_gqa)
                results[f"fp8_mse_{name}"] = float(((out.float() - out_bf16.float())**2).mean())
        except Exception as e:
            results[f"fp8_mse_{name}"] = f"error: {str(e)[:60]}"

    print(json.dumps(results, indent=2))
    with open("multi_backend_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
