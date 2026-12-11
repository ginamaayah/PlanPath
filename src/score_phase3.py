import gc
import json
import os
import platform
import time

import pandas as pd

from src.chat_messages import build_prompt
from src.common import checkpoint_dir
from src.scoring import ANSWER_KEYS, auto_score

SYSTEMS = ["zeroshot", "fewshot", "lora", "qlora", "unsloth", "merged", "local"]
SCOREBOARD_SYSTEMS = ["zeroshot", "fewshot", "lora", "qlora", "unsloth", "local"]
GRADES = {"0", "0.5", "1", "0.0", "1.0"}
PHASE2_ROWS = [
    ("base", "Small model (GPT-2 small), base", "No training"),
    ("cpt", "Small model + continued pretraining", "Full fine-tuning"),
    ("sft", "Small model + continued pretraining + SFT", "Full fine-tuning"),
]
PHASE3_ROWS = {
    "zeroshot": ("Larger model, zero-shot", "No training"),
    "fewshot": ("Larger model, 3-shot prompt", "No training"),
    "lora": ("Larger model + SFT", "LoRA (16-bit base)"),
    "qlora": ("Larger model + SFT", "QLoRA (4-bit base)"),
    "unsloth": ("Larger model + SFT", "QLoRA with Unsloth"),
    "local": ("Best model, Q4_K_M GGUF on a laptop", "Local deployment"),
}


def results_dir(cfg):
    path = cfg["phase3"]["results_dir"]
    os.makedirs(path, exist_ok=True)
    return path


def read_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_tests(cfg, limit=None):
    tests = pd.read_csv(cfg["paths"]["test_questions"], dtype=str).fillna("")
    keys = pd.DataFrame([{"id": k, "scoring": v[0], "key": v[1], "options": v[2]} for k, v in ANSWER_KEYS.items()])
    tests = tests.merge(keys, on="id", how="left")
    return tests.head(limit) if limit else tests


def hf_backend(cfg, system):
    from src.phase3 import generate_chat, load_for_inference
    base = cfg["phase3"]["model"]
    adapter = lambda run: os.path.join(checkpoint_dir(cfg, os.path.join("phase3", run)), "best")
    if system in ("zeroshot", "fewshot"):
        model, tok = load_for_inference(base)
    elif system == "lora":
        model, tok = load_for_inference(base, adapter("lora"))
    elif system in ("qlora", "unsloth"):
        model, tok = load_for_inference(base, adapter(system), four_bit=True)
    elif system == "merged":
        model, tok = load_for_inference(checkpoint_dir(cfg, os.path.join("phase3", "merged")))
    else:
        raise ValueError(system)
    mode = "few" if system == "fewshot" else "zero"

    def ask(question):
        return generate_chat(model, tok, build_prompt(cfg, question, mode), cfg["generation"]["max_new_tokens"])

    def close():
        import torch
        nonlocal model
        del model
        gc.collect()
        torch.cuda.empty_cache()

    import torch
    info = {"backend": "transformers", "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "base_model": base, "mode": mode}
    return ask, close, info


def api_backend(cfg, api_base, api_model):
    import requests
    url = api_base.rstrip("/") + "/chat/completions"

    def ask(question):
        body = {"model": api_model, "messages": build_prompt(cfg, question), "temperature": 0,
                "max_tokens": cfg["generation"]["max_new_tokens"], "stream": False}
        start = time.perf_counter()
        r = requests.post(url, json=body, timeout=600)
        latency = time.perf_counter() - start
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"] or ""
        tokens = (data.get("usage") or {}).get("completion_tokens", 0)
        return text.strip(), latency, tokens

    info = {"backend": "OpenAI-compatible API", "api_base": api_base, "api_model": api_model,
            "platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()}
    return ask, (lambda: None), info


def generate(cfg, systems, limit, api_base=None, api_model=None):
    bad = [s for s in systems if s not in SYSTEMS]
    if bad:
        raise SystemExit(f"unknown Phase 3 model(s): {bad}; choose from {SYSTEMS}")
    out = results_dir(cfg)
    tests = load_tests(cfg, limit)
    for system in systems:
        if system == "local":
            ask, close, info = api_backend(cfg, api_base or cfg["phase3"]["api_base"],
                                           api_model or cfg["phase3"]["ollama_model"])
        else:
            ask, close, info = hf_backend(cfg, system)
        rows = []
        for _, t in tests.iterrows():
            answer, latency, n_tokens = ask(t["question"])
            score, note, extracted = auto_score(answer, t["scoring"], t["key"], t["options"])
            rows.append({"id": t["id"], "question": t["question"], "expected_answer": t["expected_answer"],
                         "model_answer": answer, "scoring": t["scoring"], "key": t["key"],
                         "extracted": extracted, "score": "" if score is None else score, "note": note,
                         "latency_s": round(latency, 3), "new_tokens": n_tokens,
                         "tokens_per_s": round(n_tokens / latency, 2) if latency > 0 else "",
                         "error_cause": ""})
            print(f"[{system}] Q{t['id']}: {answer[:80]!r} -> {note}")
        close()
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, f"results_{system}.csv"), index=False, encoding="utf-8")
        total_tokens = df["new_tokens"].sum()
        total_time = df["latency_s"].sum()
        info.update({"questions": len(df), "decoding": "greedy (temperature 0)",
                     "max_new_tokens": cfg["generation"]["max_new_tokens"],
                     "tokens_per_s_overall": round(total_tokens / total_time, 2) if total_time else None,
                     "avg_latency_s": round(df["latency_s"].mean(), 3)})
        with open(os.path.join(out, f"meta_{system}.json"), "w") as f:
            json.dump(info, f, indent=2)
        auto = pd.to_numeric(df["score"], errors="coerce").dropna()
        print(f"{system}: {auto.sum():.1f} / {len(auto)} automatic questions correct; "
              f"{info['tokens_per_s_overall']} tokens/s")


def write_grading_sheet(cfg):
    out = results_dir(cfg)
    path = os.path.join(out, "grading_sheet.csv")
    old = {}
    if os.path.exists(path):
        prev = pd.read_csv(path, dtype=str).fillna("")
        old = {(r["model"], r["id"], r["model_answer"]): r for _, r in prev.iterrows()}
    rows = []
    for system in SCOREBOARD_SYSTEMS:
        f = os.path.join(out, f"results_{system}.csv")
        if not os.path.exists(f):
            print(f"no results for {system} yet")
            continue
        df = pd.read_csv(f, dtype=str).fillna("")
        for _, r in df[df["scoring"] == "hand"].iterrows():
            kept = old.get((system, r["id"], r["model_answer"]))
            rows.append({"model": system, "id": r["id"], "question": r["question"],
                         "expected_answer": r["expected_answer"], "model_answer": r["model_answer"],
                         "grader_1": kept["grader_1"] if kept is not None else "",
                         "grader_2": kept["grader_2"] if kept is not None else "",
                         "agreed": kept["agreed"] if kept is not None else "", "note": r["note"]})
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"{len(rows)} answers to grade in {path}")


def read_grades(cfg):
    sheet = pd.read_csv(os.path.join(results_dir(cfg), "grading_sheet.csv"), dtype=str).fillna("")
    problems, finals, agree = [], {}, 0
    for _, r in sheet.iterrows():
        g1, g2, ag = r["grader_1"].strip(), r["grader_2"].strip(), r["agreed"].strip()
        if g1 not in GRADES or g2 not in GRADES:
            problems.append(f"{r['model']} Q{r['id']}: grader_1/grader_2 must be 1, 0.5 or 0")
        elif float(g1) == float(g2):
            agree += 1
            finals[(r["model"], r["id"])] = float(g1)
        elif ag in GRADES:
            finals[(r["model"], r["id"])] = float(ag)
        else:
            problems.append(f"{r['model']} Q{r['id']}: graders disagree, fill 'agreed'")
    if problems:
        raise SystemExit("Grading sheet not complete:\n  " + "\n  ".join(problems))
    return finals, agree, len(sheet)


def fmt_pct(x):
    return f"{x:.1f}%"


def differences(out, a, b, label_a, label_b):
    fa, fb = os.path.join(out, f"results_{a}.csv"), os.path.join(out, f"results_{b}.csv")
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return [f"({label_a} or {label_b} not scored yet)"]
    da = pd.read_csv(fa, dtype=str).fillna("").set_index("id")
    db = pd.read_csv(fb, dtype=str).fillna("").set_index("id")
    lines = [f"| Q | {label_a} answer | {label_a} score | {label_b} answer | {label_b} score |", "|---|---|---|---|---|"]
    n = 0
    for qid in da.index:
        x, y = da.loc[qid], db.loc[qid]
        if x["model_answer"].strip() != y["model_answer"].strip():
            n += 1
            clean = lambda s: s.replace("|", "/").replace("\n", " ")
            lines.append(f"| {qid} | {clean(x['model_answer'])} | {x['score']} | {clean(y['model_answer'])} | {y['score']} |")
    lines.insert(0, f"{n} of {len(da)} questions have different answers.\n")
    return lines


def finalize(cfg):
    out = results_dir(cfg)
    finals, agree, n_graded = read_grades(cfg)
    phase2 = read_json(os.path.join(cfg["paths"]["results_dir"], "summary.json")).get("models", {})
    p2_logs = {}
    for stage in ("cpt", "sft"):
        hist = read_json(os.path.join(cfg["paths"]["results_dir"], f"{stage}_log_history.json")) or []
        run = [e for e in hist if "train_runtime" in e]
        p2_logs[stage] = f"{run[-1]['train_runtime']:.0f} s" if run else "not recorded"
    meta = {s: read_json(os.path.join(out, f"meta_{s}.json")) for s in SYSTEMS}
    gguf = read_json(os.path.join(out, "gguf_info.json"))
    summary = {"phase3": {}}

    for system in SYSTEMS:
        path = os.path.join(out, f"results_{system}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, dtype=str).fillna("")
        if system != "merged":
            for i, r in df.iterrows():
                if r["scoring"] == "hand":
                    df.at[i, "score"] = str(finals[(system, r["id"])])
            df.to_csv(path, index=False, encoding="utf-8")
            scores = pd.to_numeric(df["score"])
            refuse = df["scoring"] == "refuse"
            summary["phase3"][system] = {
                "accuracy": round(scores.mean() * 100, 1), "refusal_accuracy": round(scores[refuse].mean() * 100, 1),
                "points": float(scores.sum()), "questions": len(df),
                "avg_latency_s": round(pd.to_numeric(df["latency_s"]).mean(), 3),
                "tokens_per_s": meta.get(system, {}).get("tokens_per_s_overall")}

    lines = ["# Scoreboard", "",
             "Same 30 Phase 1 test questions for every row; greedy decoding (temperature 0), "
             f"max {cfg['generation']['max_new_tokens']} new tokens; the same scoring rule "
             "(exact match, or hand grading 1 / 0.5 / 0 by two graders).", "",
             f"Phase 3 model: {cfg['phase3']['model']}.", "",
             "| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |",
             "|---|---|---|---|---|---|---|"]
    for key, label, method in PHASE2_ROWS:
        m = phase2.get(key, {})
        mem = "—" if key == "base" else "not recorded"
        tt = "—" if key == "base" else p2_logs[key]
        acc = fmt_pct(m["accuracy"]) if m else "?"
        racc = f"{m['refusal_accuracy']:.0f}%" if m else "?"
        lines.append(f"| 2 | {label} | {method} | {acc} | {racc} | {mem} | {tt} |")
    costs = {}
    for system, (label, method) in PHASE3_ROWS.items():
        s = summary["phase3"].get(system)
        cost = read_json(os.path.join(out, f"cost_{system}.json"))
        costs[system] = cost
        if system in ("lora", "qlora", "unsloth"):
            mem = f"{cost['peak_gpu_memory_gb']} GB" if cost.get("peak_gpu_memory_gb") else "—"
            tt = f"{cost['train_time_min']} min" if cost.get("train_time_min") is not None else "—"
            if cost.get("error"):
                mem, tt = "did not run", "did not run"
        else:
            mem, tt = "—", "—"
        acc = fmt_pct(s["accuracy"]) if s else "not scored"
        racc = f"{s['refusal_accuracy']:.0f}%" if s else "not scored"
        lines.append(f"| 3 | {label} | {method} | {acc} | {racc} | {mem} | {tt} |")

    lines += ["", f"Phase 3 hand-graded answers: {n_graded}; the two graders agreed at first on {agree} of "
                  f"{n_graded} ({100 * agree / n_graded:.0f}%)." if n_graded else "",
              "Phase 2 training time is the Trainer's recorded run time on a Tesla T4; Phase 2 peak GPU memory was not recorded.",
              "", "## Phase 3 training cost", "",
              "| Run | Trainable parameters | Peak GPU memory | Training time | Steps | Adapter size | Best validation loss | GPU |",
              "|---|---|---|---|---|---|---|---|"]
    for system in ("lora", "qlora", "unsloth"):
        c = costs.get(system, {})
        if not c:
            lines.append(f"| {PHASE3_ROWS[system][1]} | not run | | | | | | |")
        elif c.get("error"):
            lines.append(f"| {PHASE3_ROWS[system][1]} | did not run: {c['error'][:80]} | | | | | | |")
        else:
            mem = f"{c['peak_gpu_memory_gb']} GB" if c.get("peak_gpu_memory_gb") is not None else "—"
            smoke = " (smoke test only)" if c.get("smoke_test") else ""
            lines.append(f"| {PHASE3_ROWS[system][1]}{smoke} | {c['trainable_params']:,} ({c['trainable_percent']}%) | "
                         f"{mem} | {c['train_time_min']} min | {c['steps']} | "
                         f"{c['adapter_size_mb']} MB | {c['best_val_loss']} | {c['gpu']} |")
    if gguf:
        local = meta.get("local", {})
        lines += ["", "## Local deployment", "",
                  f"- Adapter merged into the fp16 base: {gguf.get('adapter')}; merged answers equal adapter answers on "
                  f"{gguf.get('merge_check_same')} of {gguf.get('merge_check_total')} test questions",
                  f"- Merged 16-bit model: {gguf.get('merged_fp16_size_mb')} MB; Q4_K_M GGUF: {gguf.get('gguf_q4_size_mb')} MB",
                  f"- Laptop speed: {local.get('tokens_per_s_overall', 'not measured')} tokens/s over the 30 questions"]
    lines += ["", "## Phase 2 detail (as reported in Phase 2)", "",
              "| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) | Notes |",
              "|---|---|---|---|---|---|",
              "| Small model, base | 9.83 | 3.3% | 0% | 0.69 | GPT-2 small (124M parameters) |",
              "| + continued pretraining | 2.67 | 0.0% | 0% | 0.68 | 3 passes (best: pass 3), learning rate 5e-05 |",
              "| + SFT | 2.83 | 20.0% | 0% | 0.20 | 766 training pairs + 85 validation pairs |", "",
              "Hand-graded answers: 21; the two graders agreed at first on 19 of 21 (90%)."]
    with open("SCOREBOARD.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    deployed = gguf.get("adapter", "lora")
    diff = ["# Answer differences", "", "## LoRA vs. QLoRA", ""]
    diff += differences(out, "lora", "qlora", "LoRA", "QLoRA")
    diff += ["", f"## Laptop (Q4_K_M GGUF) vs. 16-bit merged model ({deployed} adapter)", ""]
    diff += differences(out, "merged", "local", "16-bit", "laptop")
    with open(os.path.join(out, "differences.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(diff) + "\n")
    summary["grader_initial_agreement"] = agree / n_graded if n_graded else None
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n".join(lines))
    print(f"\nwrote SCOREBOARD.md, {out}/differences.md and {out}/summary.json")
