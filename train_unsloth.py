import argparse
import json
import os
import traceback

from src.common import load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p3 = cfg["phase3"]
    set_seed(cfg["seed"])
    try:
        from unsloth import FastLanguageModel
    except Exception as e:
        os.makedirs(p3["results_dir"], exist_ok=True)
        with open(os.path.join(p3["results_dir"], "cost_unsloth.json"), "w") as f:
            json.dump({"run": "unsloth", "error": repr(e), "traceback": traceback.format_exc()}, f, indent=2)
        raise

    from src.phase3_train import start_memory_tracking, train_and_save

    start_memory_tracking()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=p3["model"], max_seq_length=p3["train"]["max_length"], dtype=None, load_in_4bit=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    lora = p3["lora"]
    model = FastLanguageModel.get_peft_model(
        model, r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=p3["unsloth_target_modules"], bias="none",
        use_gradient_checkpointing=False, random_state=cfg["seed"])
    import unsloth
    train_and_save(cfg, "unsloth", model, tokenizer, max_steps=args.max_steps, push=args.push,
                   extra={"method": "QLoRA with Unsloth (4-bit base)",
                          "unsloth_version": getattr(unsloth, "__version__", "unknown"),
                          "loaded_from": getattr(model.config, "_name_or_path", "")})


if __name__ == "__main__":
    main()
