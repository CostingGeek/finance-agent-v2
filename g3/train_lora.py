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
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

HERE = pathlib.Path(__file__).parent
MODEL = str(HERE.parent / "hf-cache" / "nemo-2407-instruct")
DATA = HERE / "sft_data.jsonl"
LORA_OUT = HERE / "lora-out"
MERGED_OUT = HERE / "merged-bf16"


def load_base():
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    from torchao.quantization.granularity import PerGroup
    tok = AutoTokenizer.from_pretrained(MODEL, fix_mistral_regex=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    quantize_(model, Int8WeightOnlyConfig(granularity=PerGroup(128)))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return tok, model


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else str(DATA)
    recs = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    print(f"loaded {len(recs)} trajectories")
    # tools identical across records; keep the first
    tools = recs[0]["tools"]
    ds = Dataset.from_list([{"messages": r["messages"], "tools": tools} for r in recs])

    tok, model = load_base()
    print("base quantized; cuda mem:", torch.cuda.memory_allocated() / 1e9, "GB")

    lora = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    cfg = SFTConfig(
        output_dir=str(HERE / "sft-trainer-out"),
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        save_steps=200,
        bf16=True,
        max_length=8192,
        packing=False,
        dataset_num_proc=4,
        seed=17,
        report_to=[],
        gradient_checkpointing=True,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    model.save_pretrained(str(LORA_OUT))
    tok.save_pretrained(str(LORA_OUT))
    print("saved LoRA to", LORA_OUT)

    # merge into a full bf16 model for GGUF export
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(str(MERGED_OUT), safe_serialization=True)
    tok.save_pretrained(str(MERGED_OUT))
    print("saved merged bf16 to", MERGED_OUT)


if __name__ == "__main__":
    main()
