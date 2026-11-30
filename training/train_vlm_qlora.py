#!/usr/bin/env python3
"""Train Model 2 (External GPU): 4-bit QLoRA fine-tuning of Qwen3-VL-2B-Instruct on Go2 VERI-SOMA episodes.

Run on an external 16-24 GB GPU workstation or cloud instance after installing `training/requirements_gpu.txt`:
  1. Export dataset from Go2 logs:
       python3 training/export_vlm_dataset.py --episodes-root datasets --out-dir datasets/vlm_sft
  2. Fine-tune Qwen3-VL-2B-Instruct with QLoRA + save merged model:
       python3 training/train_vlm_qlora.py --train-jsonl datasets/vlm_sft/vlm_sft_train.jsonl --merge-out checkpoints/go2_soma_vlm_merged
  3. Convert to Q8_0 / Q4_K_M GGUF + FP16 mmproj (via llama.cpp) and deploy on Jetson Orin CUDA llama-server or Ollama:
       ollama create go2-soma-vlm -f training/Modelfile.go2_vlm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
import torch
from torch.utils.data import Dataset


class Go2VLMJsonlDataset(Dataset):
    def __init__(self, jsonl_path: Path) -> None:
        self.rows: List[Dict[str, Any]] = [
            json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.rows[idx]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4-bit QLoRA fine-tuning for Go2-SOMA-VLM (Qwen3-VL-2B-Instruct)")
    p.add_argument("--base-model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--train-jsonl", required=True, help="Path to vlm_sft_train.jsonl from export_vlm_dataset.py")
    p.add_argument("--out-adapter", default="checkpoints/go2_soma_vlm_lora")
    p.add_argument("--merge-out", default="", help="Optional path to save merged 16-bit HF weights for GGUF export")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--dry-run-check", action="store_true", help="Verify dataset structure without downloading HF weights")
    return p.parse_args()


def _resolve_qwen3_vl_cls():
    import transformers

    if hasattr(transformers, "Qwen3VLForConditionalGeneration"):
        return transformers.Qwen3VLForConditionalGeneration
    return transformers.AutoModelForImageTextToText


def main() -> int:
    args = parse_args()
    ds = Go2VLMJsonlDataset(Path(args.train_jsonl))
    if len(ds) == 0:
        raise RuntimeError(f"Empty training dataset: {args.train_jsonl}")

    first = ds[0]
    img = Image.open(first["image"]).convert("RGB")
    print(f"Verified {len(ds)} multimodal Go2 VERI-SOMA samples (sample[0] image={img.size}).")
    if args.dry_run_check:
        return 0

    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
        vlm_cls = _resolve_qwen3_vl_cls()
    except ImportError as exc:
        raise SystemExit(
            f"Missing GPU QLoRA packages ({exc}). Install in a virtualenv on your GPU host:\n"
            f"  python3 -m venv .venv_gpu && .venv_gpu/bin/pip install -r training/requirements_gpu.txt"
        ) from exc

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    processor = AutoProcessor.from_pretrained(args.base_model, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
    model = vlm_cls.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts, images = [], []
        for item in batch:
            msgs = item["messages"]
            conv = [
                {"role": "system", "content": [{"type": "text", "text": msgs[0]["content"]}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": msgs[1]["content"]},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": msgs[2]["content"]}]},
            ]
            texts.append(processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False))
            images.append(Image.open(item["image"]).convert("RGB"))

        enc = processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        enc["labels"] = labels
        return enc

    train_args = TrainingArguments(
        output_dir=args.out_adapter,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=5,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=ds, data_collator=collate_fn)
    trainer.train()

    out_adapter = Path(args.out_adapter)
    out_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_adapter))
    processor.save_pretrained(str(out_adapter))
    print(f"Saved QLoRA adapter -> {out_adapter}")

    if args.merge_out:
        from peft import PeftModel

        print(f"Merging LoRA adapter into 16-bit base model -> {args.merge_out}...")
        base_fp16 = vlm_cls.from_pretrained(
            args.base_model, torch_dtype=torch.float16, device_map="cpu"
        )
        merged = PeftModel.from_pretrained(base_fp16, str(out_adapter)).merge_and_unload()
        merged.save_pretrained(args.merge_out)
        processor.save_pretrained(args.merge_out)
        print(f"Merged model ready for GGUF export at {args.merge_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
