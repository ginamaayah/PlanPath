import math
import os
import shutil
import time

import torch
from transformers import Trainer, TrainingArguments

from src.chat_messages import load_conversations
from src.common import checkpoint_dir
from src.data_utils import PadCollator
from src.phase3 import ChatDataset, dir_size_mb, model_card, push_folder, write_json
from src.training_utils import save_log_history


def start_memory_tracking():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb():
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if torch.cuda.is_available() else None


def cast_trainable_to_fp32(model):
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()


def load_splits(cfg, tokenizer):
    p3 = cfg["phase3"]
    rows = load_conversations(cfg)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    max_length = p3["train"]["max_length"]
    return ChatDataset(tokenizer, train, max_length), ChatDataset(tokenizer, val, max_length)


def train_and_save(cfg, run, model, tokenizer, max_steps=None, push=False, extra=None):
    p3 = cfg["phase3"]
    t = p3["train"]
    results = p3["results_dir"]
    os.makedirs(results, exist_ok=True)
    out_dir = checkpoint_dir(cfg, os.path.join("phase3", run))
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    train_ds, val_ds = load_splits(cfg, tokenizer)
    data_stats = {"train": train_ds.stats(), "val": val_ds.stats()}
    print(f"train {data_stats['train']}\nval {data_stats['val']}")

    effective = t["batch_size"] * t["gradient_accumulation_steps"]
    steps = max_steps or t["epochs"] * math.ceil(len(train_ds) / effective)
    eval_steps = min(t["eval_steps"], steps)
    cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=t["epochs"],
        max_steps=max_steps or -1,
        learning_rate=float(t["learning_rate"]),
        warmup_steps=math.ceil(steps * t["warmup_ratio"]),
        lr_scheduler_type="linear",
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        weight_decay=t["weight_decay"],
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=t["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="steps",
        logging_steps=5,
        logging_first_step=True,
        fp16=cuda,
        bf16=False,
        gradient_checkpointing=False,
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=PadCollator(tokenizer.pad_token_id))

    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    trainer.train()
    if cuda:
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    peak = peak_memory_gb()

    best_dir = os.path.join(out_dir, "best")
    trainer.model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    save_log_history(trainer.state.log_history, results, run)

    trainable, total = trainer.model.get_nb_trainable_parameters()
    cost = {
        "run": run, "base_model": p3["model"],
        "trainable_params": int(trainable), "total_params": int(total),
        "trainable_percent": round(100 * trainable / total, 3),
        "peak_gpu_memory_gb": peak, "train_time_s": round(train_seconds, 1),
        "train_time_min": round(train_seconds / 60, 1),
        "adapter_size_mb": dir_size_mb(best_dir),
        "best_val_loss": round(trainer.state.best_metric, 4) if trainer.state.best_metric else None,
        "best_checkpoint": trainer.state.best_model_checkpoint, "steps": trainer.state.global_step,
        "train_examples": len(train_ds), "val_examples": len(val_ds), "max_length": t["max_length"],
        "data": data_stats, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "adapter_dir": best_dir, "smoke_test": bool(max_steps),
    }
    if extra:
        cost.update(extra)
    with open(os.path.join(best_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(model_card(cfg, run, cost))
    write_json(os.path.join(results, f"cost_{run}.json"), cost)
    write_json(os.path.join(results, f"cost_{run}.json"), cost)
    write_json(os.path.join(results, f"cost_{run}.json"), cost)
    write_json(os.path.join(results, f"cost_{run}.json"), cost)
    if push and not max_steps:
        org = p3["hf_org"] or os.environ.get("HF_ORG", "")
        if not org:
            raise SystemExit("set phase3.hf_org in config.yaml (or HF_ORG) to push")
        cost["hub_url"] = push_folder(best_dir, f"{org}/planpath-{run}")
    write_json(os.path.join(results, f"cost_{run}.json"), cost)
    print({k: v for k, v in cost.items() if k != "data"})
    return cost
