"""Compare full fine-tuning and LoRA on pretrained GPT-2.

This is a small-scale WikiText-2 adaptation study, not a reproduction of every
experiment in the original LoRA paper.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def prepare_data(tokenizer, block_size: int, limit_samples: int):
    # Use the fully-qualified dataset repository ID for current HF Hub tooling.
    raw = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

    def tokenize(batch):
        return tokenizer(batch["text"])

    tokenized = raw.map(tokenize, batched=True, remove_columns=raw["train"].column_names)

    def group_texts(examples):
        concatenated = {key: sum(examples[key], []) for key in examples}
        total = (len(concatenated["input_ids"]) // block_size) * block_size
        return {
            key: [values[i:i + block_size] for i in range(0, total, block_size)]
            for key, values in concatenated.items()
        }

    grouped = tokenized.map(group_texts, batched=True)
    train = grouped["train"]
    valid = grouped["validation"]
    if limit_samples > 0:
        train = train.select(range(min(limit_samples, len(train))))
        valid = valid.select(range(min(max(100, limit_samples // 10), len(valid))))
    return train, valid


def run_experiment(name: str, model_name: str, train_data, eval_data,
                   tokenizer, output_root: Path, epochs: float,
                   batch_size: int, learning_rate: float, use_lora: bool,
                   rank: int):
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.config.use_cache = False

    if use_lora:
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.05,
            target_modules=["c_attn"],
        )
        model = get_peft_model(model, config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    args = TrainingArguments(
        output_dir=str(output_root / name),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        fp16=torch.cuda.is_available(),
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    started = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - started
    metrics = trainer.evaluate()
    peak_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() else None
    )

    result = {
        "experiment": name,
        "model": model_name,
        "method": "LoRA" if use_lora else "full_finetuning",
        "rank": rank if use_lora else None,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
        "training_seconds": elapsed,
        "peak_cuda_memory_mb": peak_memory_mb,
        "eval_loss": metrics.get("eval_loss"),
        "eval_perplexity": (
            math.exp(metrics["eval_loss"])
            if metrics.get("eval_loss") is not None
            and metrics["eval_loss"] < 20 else None
        ),
    }

    trainer.save_model(str(output_root / name / "final_model"))
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--result-file", default="comparison.json",
                        help="JSON filename written inside --output-dir")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--limit-samples", type=int, default=1000)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--only-lora", action="store_true",
                        help="Run only LoRA; useful for rank ablations")
    args = parser.parse_args()

    if args.rank <= 0:
        parser.error("--rank must be a positive integer")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data, eval_data = prepare_data(
        tokenizer, args.block_size, args.limit_samples
    )

    experiments = (
        [("lora", True)]
        if args.only_lora
        else [("full_finetuning", False), ("lora", True)]
    )

    results = []
    for name, use_lora in experiments:
        results.append(run_experiment(
            name=name,
            model_name=args.model_name,
            train_data=train_data,
            eval_data=eval_data,
            tokenizer=tokenizer,
            output_root=output_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            use_lora=use_lora,
            rank=args.rank,
        ))

    result_path = output_root / args.result_file
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved results to {result_path}")


if __name__ == "__main__":
    main()
