import time, torch
from transformers import AutoConfig, QuantoConfig
import transformers.models.ministral3.modeling_ministral3 as mm
import transformers.models.ministral3.configuration_ministral3 as mc

t0 = time.time()
cfg = AutoConfig.from_pretrained("hf-cache/devstral-small-2-hf")
tcfg = cfg.text_config.to_dict()
tcfg.pop("model_type", None)
cfg2 = mc.Ministral3Config(**tcfg)
cfg2.quantization_config = None
qc = QuantoConfig(weights="int8")
m = mm.Ministral3ForCausalLM.from_pretrained(
    "hf-cache/devstral-small-2-hf",
    config=cfg2,
    dtype=torch.bfloat16,
    device_map="cuda",
    attn_implementation="sdpa",
    quantization_config=qc,
)
print("loaded in", round(time.time() - t0, 1), "s")
print("cuda mem GB:", round(torch.cuda.memory_allocated() / 1e9, 1))
print("params:", round(sum(p.numel() for p in m.parameters()) / 1e9, 1), "B")
import torch.nn as nn
q = sum(1 for mod in m.modules() if mod.__class__.__name__ == "QuantoQuantizedLinear")
print("quantized linear layers:", q)
