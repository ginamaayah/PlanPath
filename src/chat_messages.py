import csv
import json


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pair_to_messages(system_prompt, question, answer=None):
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question.strip()}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages


def load_conversations(cfg):
    system = cfg["phase3"]["system_prompt"]
    with open(cfg["paths"]["test_questions"], encoding="utf-8-sig") as f:
        test_questions = {r["question"].strip().lower() for r in csv.DictReader(f)}
    rows = []
    for p in read_jsonl(cfg["paths"]["sft_pairs"]):
        if p["question"].strip().lower() in test_questions:
            raise ValueError(f"{p['id']} repeats a test question")
        rows.append({"id": p["id"], "split": p["split"], "type": p["type"],
                     "messages": pair_to_messages(system, p["question"], p["answer"])})
    return rows


def few_shot_messages(cfg):
    rows = {r["id"]: r for r in load_conversations(cfg)}
    shots = []
    for sid in cfg["phase3"]["few_shot_ids"]:
        r = rows[sid]
        if r["split"] != "train":
            raise ValueError(f"few-shot example {sid} is not a training pair")
        shots.extend(r["messages"][1:])
    return shots


def build_prompt(cfg, question, mode="zero"):
    messages = [{"role": "system", "content": cfg["phase3"]["system_prompt"]}]
    if mode == "few":
        messages.extend(few_shot_messages(cfg))
    messages.append({"role": "user", "content": question.strip()})
    return messages
