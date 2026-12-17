import torch
import torch.nn.functional as F
print("flash:", torch.backends.cuda.flash_sdp_enabled())
print("mem_eff:", torch.backends.cuda.mem_efficient_sdp_enabled())
print("math:", torch.backends.cuda.math_sdp_enabled())
for seq in (8192, 16384):
    q = torch.randn(1, 32, seq, 128, device="cuda", dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    o = F.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
    print(f"seq={seq} peak GB: {torch.cuda.max_memory_allocated()/1e9:.2f}")
    del q, o
    torch.cuda.empty_cache()
