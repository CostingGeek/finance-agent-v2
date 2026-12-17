"""Smoke test: load Nemo-2407 int4 (torchao) + attach LoRA + one forward pass."""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "hf-cache/nemo-2407-instruct"

tok = AutoTokenizer.from_pretrained(MODEL, fix_mistral_regex=True)
rec = json.loads(open("g3/sft_smoke.jsonl", encoding="utf-8").readline())
text = tok.apply_chat_template(rec["messages"], tools=rec["tools"], tokenize=False)
print("templated chars:", len(text))

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True)
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from torchao.quantization.granularity import PerGroup
quantize_(model, Int8WeightOnlyConfig(granularity=PerGroup(128)))
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = model.to("cuda")
print("after quant+move, cuda mem GB:", torch.cuda.memory_allocated() / 1e9)

lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()

ids = tok(text, return_tensors="pt").input_ids[:, :2048].to("cuda")
with torch.no_grad():
    out = model(input_ids=ids)
print("forward OK, logits shape:", out.logits.shape, "cuda mem GB:", torch.cuda.memory_allocated() / 1e9)
