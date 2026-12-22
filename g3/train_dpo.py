"""G5: DPO fine-tune of the G4 SFT model (Mistral-Nemo-Instruct-2407).

- Policy init: merged bf16 SFT checkpoint (merged-bf16-g4) + fresh LoRA adapters.
- Reference model: memory-free — passing a PeftModel with ref_model=None makes
  TRL use the base weights with adapters disabled (no second 24 GB copy, fits
  the 45.9 GB CUDA window on the RTX Spark).
- Data: g3/dpo_pairs.jsonl in TRL conversational format
  {"prompt": [...], "chosen": [...], "rejected": [...]}.
- Output: LoRA adapter in g3/lora-out<suffix>, merged bf16 in g3/merged-bf16<suffix>.

Usage:
  train_dpo.py [data] [epochs] [lora_r] [lora_alpha] [max_length] [suffix] [model_path]
"""

import os

# transformers 5.x hub kernels (liger) need triton, unavailable on win-arm64
os.environ["USE_HUB_KERNELS"] = "NO"

import pathlib
import sys

import torch

# Reuse the flash-SDPA patch + base loader from train_lora (module import only;
# its main() is guarded by __main__).
from train_lora import load_base

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from trl import DPOConfig, DPOTrainer

# datasets 5.x spawns a worker pool for map() even at num_proc=1, and the worker
# crashes on accelerate logging (PartialState not initialized under Windows spawn).
# Force in-process mapping.
_orig_map = Dataset.map


def _map_inproc(self, *a, **k):
    k["num_proc"] = None
    return _orig_map(self, *a, **k)


Dataset.map = _map_inproc

HERE = pathlib.Path(__file__).parent
DEFAULT_MODEL = str(HERE / "merged-bf16-g4")
DEFAULT_DATA = HERE / "dpo_pairs.jsonl"


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_DATA)
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    lora_r = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    lora_alpha = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    max_length = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
    suffix = sys.argv[6] if len(sys.argv) > 6 else "-dpo"
    model_path = sys.argv[7] if len(sys.argv) > 7 else DEFAULT_MODEL
    lora_out = HERE / f"lora-out{suffix}"
    merged_out = HERE / f"merged-bf16{suffix}"

    recs = [__import__("json").loads(l) for l in open(data_path, encoding="utf-8")]
    print(f"loaded {len(recs)} preference pairs")
    ds = Dataset.from_list(recs)

    tok, model = load_base(model_path)
    print("base loaded; cuda mem:", torch.cuda.memory_allocated() / 1e9, "GB")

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

    cfg = DPOConfig(
        output_dir=str(HERE / "dpo-trainer-out"),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        beta=0.1,
        max_length=max_length,
        logging_steps=1,
        save_steps=50,
        bf16=True,
        dataset_num_proc=1,  # >1 breaks on Windows spawn (accelerate state in workers)
        seed=17,
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # ref_model=None + PeftModel => TRL disables adapters on the shared base as ref
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    model.save_pretrained(str(lora_out))
    tok.save_pretrained(str(lora_out))
    print("saved LoRA to", lora_out)

    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(str(merged_out), safe_serialization=True)
    tok.save_pretrained(str(merged_out))
    print("saved merged bf16 to", merged_out)


if __name__ == "__main__":
    main()
