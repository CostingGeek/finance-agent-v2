import torch
import torch.nn.functional as F

def repeat_kv(h, n):
    return h.repeat_interleave(n, dim=1)

for seq in (8192, 16384):
    q = torch.randn(1, 32, seq, 128, device="cuda", dtype=torch.bfloat16)
    k = repeat_kv(torch.randn(1, 8, seq, 128, device="cuda", dtype=torch.bfloat16), 4)
    v = repeat_kv(torch.randn(1, 8, seq, 128, device="cuda", dtype=torch.bfloat16), 4)
    torch.cuda.reset_peak_memory_stats()
    try:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        torch.cuda.synchronize()
        print(f"seq={seq} repeated-kv causal peak GB: {torch.cuda.max_memory_allocated()/1e9:.2f} OK")
    except Exception as e:
        print(f"seq={seq} failed: {type(e).__name__} {str(e)[:100]}")
    del q, k, v
    torch.cuda.empty_cache()
