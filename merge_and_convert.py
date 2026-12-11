import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd
import torch
from peft import PeftModel

from src.chat_messages import build_prompt
from src.common import checkpoint_dir, load_config, set_seed
from src.phase3 import dir_size_mb, generate_chat, load_base, load_tokenizer, write_json


def answers(cfg, model, tokenizer, questions):
    out = []
    for q in questions:
        text, _, _ = generate_chat(model, tokenizer, build_prompt(cfg, q), cfg["generation"]["max_new_tokens"])
        out.append(text)
    return out


def run(cmd):
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--adapter", default="lora", choices=["lora", "qlora", "unsloth"])
    ap.add_argument("--llama-cpp", default="llama.cpp")
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p3 = cfg["phase3"]
    set_seed(cfg["seed"])
    results = p3["results_dir"]
    adapter_dir = os.path.join(checkpoint_dir(cfg, os.path.join("phase3", args.adapter)), "best")
    merged_dir = checkpoint_dir(cfg, os.path.join("phase3", "merged"))
    gguf_dir = checkpoint_dir(cfg, os.path.join("phase3", "gguf"))

    tests = pd.read_csv(cfg["paths"]["test_questions"], dtype=str).fillna("")
    tokenizer = load_tokenizer(adapter_dir)
    model = PeftModel.from_pretrained(load_base(p3["model"]), adapter_dir)
    model.config.use_cache = True
    model.eval()
    with_adapter = answers(cfg, model, tokenizer, tests["question"])
    model = model.merge_and_unload()
    model.eval()
    merged = answers(cfg, model, tokenizer, tests["question"])
    check = pd.DataFrame({"id": tests["id"], "question": tests["question"],
                          "adapter_answer": with_adapter, "merged_answer": merged})
    check["same"] = check["adapter_answer"] == check["merged_answer"]
    check.to_csv(os.path.join(results, "merge_check.csv"), index=False, encoding="utf-8")
    print(f"merged answers equal adapter answers on {int(check['same'].sum())} of {len(check)} questions")

    if os.path.exists(merged_dir):
        shutil.rmtree(merged_dir)
    model = model.to(torch.float16)
    model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    info = {"adapter": args.adapter, "adapter_dir": adapter_dir, "merged_dir": merged_dir,
            "merged_fp16_size_mb": dir_size_mb(merged_dir),
            "merge_check_same": int(check["same"].sum()), "merge_check_total": len(check)}
    del model
    torch.cuda.empty_cache()

    if not args.skip_gguf:
        os.makedirs(gguf_dir, exist_ok=True)
        f16 = os.path.join(gguf_dir, "planpath-f16.gguf")
        q4 = os.path.join(gguf_dir, "planpath-Q4_K_M.gguf")
        run([sys.executable, os.path.join(args.llama_cpp, "convert_hf_to_gguf.py"), merged_dir,
             "--outfile", f16, "--outtype", "f16"])
        run([os.path.join(args.llama_cpp, "build", "bin", "llama-quantize"), f16, q4, "Q4_K_M"])
        info.update({"gguf_f16": f16, "gguf_f16_size_mb": round(os.path.getsize(f16) / 1024 ** 2, 1),
                     "gguf_q4": q4, "gguf_q4_size_mb": round(os.path.getsize(q4) / 1024 ** 2, 1),
                     "quantization": "Q4_K_M", "converter": "llama.cpp convert_hf_to_gguf.py + llama-quantize"})
        shutil.copy("Modelfile", os.path.join(gguf_dir, "Modelfile"))
        if args.push:
            from huggingface_hub import HfApi
            org = p3["hf_org"] or os.environ.get("HF_ORG", "")
            if not org:
                raise SystemExit("set phase3.hf_org in config.yaml (or HF_ORG) to push")
            repo = f"{org}/planpath-gguf"
            api = HfApi(token=os.environ.get("HF_TOKEN"))
            api.create_repo(repo, private=True, exist_ok=True)
            for path in (q4, os.path.join(gguf_dir, "Modelfile")):
                api.upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path), repo_id=repo)
            with open(os.path.join(gguf_dir, "README.md"), "w", encoding="utf-8") as f:
                f.write(f"# PlanPath GGUF\n\n{p3['model']} with the PlanPath {args.adapter} adapter merged into "
                        f"the fp16 base, converted with llama.cpp and quantized to Q4_K_M "
                        f"({info['gguf_q4_size_mb']} MB).\n\nRun locally:\n\n```\nollama create "
                        f"{p3['ollama_model']} -f Modelfile\nollama run {p3['ollama_model']} --verbose\n```\n\n"
                        "Answers only from the JUST CIS study plan no. 766; confirm with your academic advisor.\n")
            api.upload_file(path_or_fileobj=os.path.join(gguf_dir, "README.md"), path_in_repo="README.md",
                            repo_id=repo)
            info["hub_url"] = f"https://huggingface.co/{repo}"
    write_json(os.path.join(results, "gguf_info.json"), info)
    print(info)


if __name__ == "__main__":
    main()
