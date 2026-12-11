import json
import os
import time

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def bnb_config():
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.float16)


def load_tokenizer(name_or_path):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base(name_or_path, four_bit=False):
    if four_bit:
        model = AutoModelForCausalLM.from_pretrained(name_or_path, quantization_config=bnb_config(),
                                                     dtype=torch.float16, device_map={"": 0})
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype).to(device)
    model.config.use_cache = False
    return model


def load_for_inference(base, adapter=None, four_bit=False):
    tokenizer = load_tokenizer(adapter or base)
    model = load_base(base, four_bit)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def render(tokenizer, messages, add_generation_prompt):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def encode_conversation(tokenizer, messages, max_length):
    prompt_text = render(tokenizer, messages[:-1], add_generation_prompt=True)
    full_text = render(tokenizer, messages, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template: the prompt is not a prefix of the full conversation")
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels, "full_length": len(prompt_ids) + len(answer_ids)}


class ChatDataset(Dataset):
    def __init__(self, tokenizer, rows, max_length):
        self.max_length = max_length
        self.items = [encode_conversation(tokenizer, r["messages"], max_length) for r in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x = self.items[i]
        return {"input_ids": x["input_ids"], "labels": x["labels"]}

    def stats(self):
        lengths = sorted(x["full_length"] for x in self.items)
        answer = sum(sum(1 for t in x["labels"] if t != -100) for x in self.items)
        total = sum(len(x["input_ids"]) for x in self.items)
        return {"examples": len(lengths), "max_tokens": lengths[-1],
                "p95_tokens": lengths[int(0.95 * (len(lengths) - 1))],
                "truncated": sum(1 for n in lengths if n > self.max_length),
                "answer_tokens": answer, "all_tokens": total}


def stop_ids(tokenizer):
    ids = {tokenizer.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return sorted(i for i in ids if i is not None)


@torch.no_grad()
def generate_chat(model, tokenizer, messages, max_new_tokens):
    text = render(tokenizer, messages, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            eos_token_id=stop_ids(tokenizer), pad_token_id=tokenizer.pad_token_id)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    latency = time.perf_counter() - start
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    n = int(sum(1 for t in new_tokens.tolist() if t not in stop_ids(tokenizer)))
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), latency, n


def dir_size_mb(path, suffixes=(".safetensors", ".bin")):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            if name.endswith(suffixes):
                total += os.path.getsize(os.path.join(root, name))
    return round(total / 1024 ** 2, 1)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def model_card(cfg, run, cost):
    p3 = cfg["phase3"]
    t = p3["train"]
    lora = p3["lora"]
    method = {"lora": "LoRA on the 16-bit (fp16) base model",
              "qlora": "QLoRA: LoRA on the 4-bit NF4 base model (bitsandbytes)",
              "unsloth": "QLoRA with Unsloth on the 4-bit base model"}[run]
    return f"""---
base_model: {p3['model']}
library_name: peft
tags: [lora, course-advising]
---

# PlanPath {run} adapter

Course-advising assistant for the JUST B.Sc. Computer Information Systems study plan (plan no. 766).
Team project for the course Building LLM Systems: From Models to Production (team PlanPath).

- Base model: {p3['model']}
- Method: {method}
- Training data: {cost.get('train_examples')} question-answer conversations built from the study plan, {cost.get('val_examples')} for validation; none of the 30 test questions or their 17 test courses
- LoRA: r={lora['r']}, alpha={lora['alpha']}, dropout={lora['dropout']}, target modules {lora['target_modules'] if run != 'unsloth' else ', '.join(p3['unsloth_target_modules'])}
- Training: learning rate {t['learning_rate']}, warmup {t['warmup_ratio']}, batch {t['batch_size']} x {t['gradient_accumulation_steps']} accumulation, {t['epochs']} epochs, seed {cfg['seed']}, loss on assistant answers only, best checkpoint by validation loss
- Trainable parameters: {cost.get('trainable_params'):,}
- Best validation loss: {cost.get('best_val_loss')}
- Peak GPU memory: {cost.get('peak_gpu_memory_gb')} GB ({cost.get('gpu')}); training time: {cost.get('train_time_min')} min

## Limits

Answers only from the 2023 study plan no. 766. It does not know course offerings, instructors, schedules or exceptions, and it can be wrong; students should confirm with their academic advisor.
"""


def push_folder(folder, repo_id):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, private=True, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo_id)
    return f"https://huggingface.co/{repo_id}"
