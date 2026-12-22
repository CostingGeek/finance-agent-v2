import os
os.environ["USE_HUB_KERNELS"] = "NO"
import pathlib
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
HERE = pathlib.Path(__file__).parent
base = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "merged-bf16-g4")
adapter = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "lora-out-dpo")
out = sys.argv[3] if len(sys.argv) > 3 else str(HERE / "merged-bf16-dpo")

tok = AutoTokenizer.from_pretrained(base, fix_mistral_regex=True)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model = PeftModel.from_pretrained(model, adapter)
merged = model.merge_and_unload().to(torch.bfloat16)
merged.save_pretrained(out, safe_serialization=True)
tok.save_pretrained(out)
print("saved merged bf16 to", out)
