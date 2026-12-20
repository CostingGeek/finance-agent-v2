"""G3: QLoRA-style fine-tune of Mistral-Nemo-Instruct-2407 on clean SFT trajectories.

- Base: int4 weight-only quantization via torchao (bitsandbytes has no win-arm64
  build); LoRA adapters in bf16 on all attention + MLP projections.
- Data: g3/sft_data.jsonl (messages + tools), chat template with tools.
- Output: LoRA adapter in g3/lora-out, plus merged bf16 model in g3/merged-bf16.
"""
import json
import pathlib
import sys

import torch

# Force SDPA off the materializing math backend (win-arm64 has no triton for
# flex; math OOMs on long seqs). Flash/mem-efficient (cutlass) handle masks
# in O(seq) memory.
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

# transformers' sdpa path only uses flash when attention_mask is None; an
# all-ones padding mask forces the materializing math/cudnn path (OOM on
# 16k seqs, and cudnn has no plan on Blackwell). Drop all-ones masks so flash
# is used. win-arm64 has no triton, so flex is unavailable.
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

def _sdpa_flash(module, query, key, value, attention_mask=None, dropout_p=0.0, is_causal=None, scale=None, **kwargs):
    import torch.nn.functional as F
    # drop all-ones padding masks; without a mask SDPA can use flash
    if attention_mask is not None and attention_mask.numel() > 0:
        try:
            flat = attention_mask.reshape(-1)
            if attention_mask.dtype == torch.bool:
                if bool(flat.all()):
                    attention_mask = None
            elif float(flat.min()) == 1.0:
                attention_mask = None
        except Exception:
            pass
    if attention_mask is not None:
        raise RuntimeError("non-trivial attention mask: flash path only supports unmasked")
    # expand GQA kv heads to q heads so the flash kernel engages (enable_gqa
    # path materializes on win-arm64 cu128)
    if key.shape[1] != query.shape[1]:
        n = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(n, dim=1)
        value = value.repeat_interleave(n, dim=1)
    q_len = query.shape[2]
    causal = (is_causal if is_causal is not None else True) and q_len > 1
    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=None,
        dropout_p=dropout_p if getattr(module, "training", False) else 0.0,
        is_causal=bool(causal), scale=scale,
    )
    return out, None

ALL_ATTENTION_FUNCTIONS.register("sdpa", _sdpa_flash)

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

HERE = pathlib.Path(__file__).parent
MODEL = str(HERE.parent / "hf-cache" / "nemo-2407-instruct")
DATA = HERE / "sft_data.jsonl"
LORA_OUT = HERE / "lora-out"
MERGED_OUT = HERE / "merged-bf16"


def load_base(model_path, quant8=False):
    try:
        tok = AutoTokenizer.from_pretrained(model_path, fix_mistral_regex=True)
    except (ValueError, TypeError, KeyError):
        tok = AutoTokenizer.from_pretrained(model_path)
    if quant8:
        # 24B base: bf16 = 48 GB > 32 GB RAM / 45.9 GB CUDA window. Use quanto int8
        # weight-only quantization at load time (quantized on the fly).
        from transformers import AutoConfig, QuantoConfig
        cfg = AutoConfig.from_pretrained(model_path)
        cfg.quantization_config = None  # checkpoint may ship an fp8 config
        qc = QuantoConfig(weights="int8")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, config=cfg, dtype=torch.bfloat16, device_map="cuda",
                attn_implementation="sdpa", quantization_config=qc,
            )
        except ValueError:
            # mistral3 wrapper: quanto only engages on the top-level class
            from transformers.models.mistral3 import modeling_mistral3 as _m3
            model = _m3.Mistral3ForConditionalGeneration.from_pretrained(
                model_path, config=cfg, dtype=torch.bfloat16, device_map="cuda",
                attn_implementation="sdpa", quantization_config=qc,
                ignore_mismatched_sizes=True,
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
    model.config.use_cache = False
    # not a kbit-quantized base: just enable checkpointing (prepare_model_for_kbit_training
    # upcasts norms to fp32 and OOMs the 45.9 GB window)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return tok, model


def main():
    # argv: [data_path] [epochs] [lora_r] [lora_alpha] [max_length]
    data_path = sys.argv[1] if len(sys.argv) > 1 else str(DATA)
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    lora_r = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    lora_alpha = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    max_length = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
    suffix = sys.argv[6] if len(sys.argv) > 6 else ""
    model_path = sys.argv[7] if len(sys.argv) > 7 else MODEL
    quant8 = len(sys.argv) > 8 and sys.argv[8] == "int8"
    lora_out = HERE / f"lora-out{suffix}"
    merged_out = HERE / f"merged-bf16{suffix}"
    recs = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    print(f"loaded {len(recs)} trajectories")
    # tools identical across records; keep the first
    tools = recs[0]["tools"]
    ds = Dataset.from_list([{"messages": r["messages"], "tools": tools} for r in recs])

    tok, model = load_base(model_path, quant8=quant8)
    print("base quantized; cuda mem:", torch.cuda.memory_allocated() / 1e9, "GB")

    lora = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    cfg = SFTConfig(
        output_dir=str(HERE / "sft-trainer-out"),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        logging_steps=2,
        save_steps=500,
        bf16=True,
        max_length=max_length,
        packing=False,
        dataset_num_proc=4,
        seed=17,
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    model.save_pretrained(str(lora_out))
    tok.save_pretrained(str(lora_out))
    print("saved LoRA to", lora_out)

    # merge into a full bf16 model for GGUF export
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(str(merged_out), safe_serialization=True)
    tok.save_pretrained(str(merged_out))
    print("saved merged bf16 to", merged_out)


if __name__ == "__main__":
    main()
