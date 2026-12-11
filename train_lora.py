import argparse

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.common import load_config, set_seed
from src.phase3 import load_base, load_tokenizer
from src.phase3_train import cast_trainable_to_fp32, start_memory_tracking, train_and_save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p3 = cfg["phase3"]
    set_seed(cfg["seed"])
    run = "qlora" if args.four_bit else "lora"

    start_memory_tracking()
    tokenizer = load_tokenizer(p3["model"])
    model = load_base(p3["model"], four_bit=args.four_bit)
    if args.four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    lora = p3["lora"]
    config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                        target_modules=lora["target_modules"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    cast_trainable_to_fp32(model)
    model.print_trainable_parameters()
    train_and_save(cfg, run, model, tokenizer, max_steps=args.max_steps, push=args.push,
                   extra={"method": "QLoRA (4-bit NF4 base)" if args.four_bit else "LoRA (fp16 base)"})


if __name__ == "__main__":
    main()
