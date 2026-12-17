import torch
import torch.nn.functional as F

for seq in (8192, 16384):
    q = torch.randn(1, 32, seq, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 8, seq, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 8, seq, 128, device="cuda", dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    try:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=None, enable_gqa=True)
        torch.cuda.synchronize()
        print(f"seq={seq} GQA+causal+enable_gqa peak GB: {torch.cuda.max_memory_allocated()/1e9:.2f} OK")
    except Exception as e:
        print(f"seq={seq} failed: {type(e).__name__} {str(e)[:120]}")
    del q, k, v
    torch.cuda.empty_cache()
