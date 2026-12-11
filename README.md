# PlanPath: Course-Advising Assistant for JUST CIS Students

Building LLM Systems: From Models to Production, team project.
Phase 2 trains GPT-2 small (124M parameters) on the JUST B.Sc. CIS study plan in two stages (continued pretraining, then supervised fine-tuning) and scores the base, continued-pretrained and fine-tuned models on the 30 Phase 1 test questions.
Phase 3 fine-tunes SmolLM2-1.7B-Instruct on the same SFT pairs with LoRA, QLoRA and Unsloth, merges the best adapter, converts it to a Q4_K_M GGUF file and runs it on a laptop with Ollama.

Data source: JUST B.Sc. CIS study plan no. 766, https://www.just.edu.jo/FacultiesandDepartments/it/Departments/cis/Pages/viewplan.aspx?planno=766

## Setup

Use Google Colab with a T4 GPU (Runtime > Change runtime type > T4 GPU). Clone this repository, then:

```
pip install transformers accelerate pyyaml pandas matplotlib pypdf beautifulsoup4 lxml requests
export CHECKPOINTS_ROOT=/content/drive/MyDrive/PlanPath/checkpoints
```

`CHECKPOINTS_ROOT` makes the scripts save checkpoints to Google Drive (mount Drive first).

All settings (model, paths, learning rates, epochs, block size, seed, generation length) are in `config.yaml`. The random seed is 42.

## Phase 2: how to train

```
python src/fetch_course_docs.py   # optional: syllabi and course descriptions from services.just.edu.jo
python src/prepare_cpt.py         # corpus -> data/cpt/train.jsonl and heldout.jsonl (90/10 split by document)
python src/make_sft_pairs.py      # SFT pairs -> data/sft_pairs.jsonl (no test-set courses)
python train_cpt.py               # continued pretraining
python train_sft.py               # supervised fine-tuning
```

Run `python train_cpt.py --fraction 0.05 --epochs 1` and `python train_sft.py --fraction 0.05 --epochs 1` first to test the pipeline on 5% of the data.

Continued pretraining uses 512-token blocks, learning rate 5e-5 and up to 3 passes, saves a checkpoint after each pass, and stops when validation loss stops falling. The pass with the lowest validation loss becomes the final model.

Supervised fine-tuning uses the chat template `<|user|>\n{question}\n<|assistant|>\n{answer}<|end|>`. The three markers are added as special tokens, and the loss is computed on answer tokens only.

## Phase 2: how to score

```
python score.py              # runs base, cpt and sft on the 30 test questions
python score.py --finalize   # after hand grading: final scores and SCOREBOARD.md
```

`score.py` calls all three models through the same function (`src/models.py: generate_answer`) with greedy decoding and the same maximum answer length. It writes one results file per model (`results/phase2/results_base.csv`, `results_cpt.csv`, `results_sft.csv`) with the question, expected answer, model answer, score and a note.

Scoring: questions with a short answer (a number, a course code, yes/no, a requirement group) are scored automatically by exact match after normalizing case and spaces; the rule for each question is in `src/scoring.py` (`ANSWER_KEYS`). The 7 longer answers are graded by hand by two team members in `results/phase2/grading_sheet.csv` (1, 0.5 or 0). Disagreements are settled in the `agreed` column, and `--finalize` reports how often the graders agreed at first. Refusal accuracy is the share of the 3 should-refuse questions (28-30) that the model declines.

## Phase 2: where the checkpoints are

Checkpoints are not in Git. The final models are on the Hugging Face Hub (private; access by invitation to the team organization):

- Continued-pretrained model: https://huggingface.co/llm-course-planpath/planpath-cpt
- Fine-tuned model: https://huggingface.co/llm-course-planpath/planpath-sft
- Base model: `gpt2` from the Hugging Face Hub

A copy of the training checkpoints is also saved to Google Drive:

- Continued-pretrained model: `MyDrive/PlanPath/checkpoints/cpt/final`
- Fine-tuned model: `MyDrive/PlanPath/checkpoints/sft/final`

## Phase 3: setup

Use Google Colab with a T4 GPU and the notebook steps in this order. Mount Google Drive, clone this repository, then:

```
pip install -U peft bitsandbytes accelerate huggingface_hub pyyaml pandas matplotlib
export CHECKPOINTS_ROOT=/content/drive/MyDrive/PlanPath/checkpoints
export HF_TOKEN=...   # only for uploading to the Hugging Face organization
```

All Phase 3 settings are in the `phase3` section of `config.yaml`: the model (`HuggingFaceTB/SmolLM2-1.7B-Instruct`), the system prompt, the 3 few-shot examples, the LoRA settings and the training settings. The random seed is 42 for every run.

## Phase 3: data

`train_lora.py` and `train_unsloth.py` reuse `data/sft_pairs.jsonl` (766 training pairs, 85 validation pairs). Each pair becomes a conversation in the messages format (system prompt, user question, assistant answer), and the model's own chat template (`apply_chat_template`, ChatML for SmolLM2) builds every example. The loss is computed on the assistant answer only. The scripts stop if a training pair repeats one of the 30 test questions; the 17 test courses were already left out of the pairs in Phase 2. The few-shot examples (`sft_0091`, `sft_0093`, `sft_0111`) are training pairs.

## Phase 3: how to train

```
python score.py --phase 3 --models zeroshot fewshot   # baselines before any training
python train_lora.py --max-steps 60                     # smoke test
python train_lora.py --4bit --max-steps 60              # smoke test
python train_lora.py --push                             # LoRA, 16-bit (fp16) base model
python train_lora.py --4bit --push                      # QLoRA, 4-bit NF4 base model
python train_unsloth.py                                 # QLoRA with Unsloth (fresh runtime: pip install unsloth)
```

LoRA and QLoRA use the same settings; the only difference is `--4bit`, which loads the base model with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)`. Settings: `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear")`, learning rate 2e-4, 10% warmup, batch size 2 with 8 gradient accumulation steps (effective 16), 3 epochs, maximum length 256 tokens, fp16 on the T4, no gradient checkpointing. Validation loss is computed every 25 steps and the checkpoint with the lowest validation loss is kept. The Unsloth run uses the same model, data, rank, alpha, dropout, learning rate, batch size and number of steps, with the seven projection layers as target modules.

Each run writes `results/phase3/cost_<run>.json` (trainable parameters, peak GPU memory from `torch.cuda.max_memory_allocated()` after training, wall-clock training time, adapter size on disk, best validation loss) and its loss curve. Each run is a separate Python process, so the peak memory counter starts from zero for each run.

## Phase 3: deployment

```
python merge_and_convert.py --adapter lora --llama-cpp /content/llama.cpp --push
```

The script merges the adapter into the fp16 base model, checks that the merged model gives the same answers as the adapter on the 30 test questions (`results/phase3/merge_check.csv`), converts the merged model with llama.cpp (`convert_hf_to_gguf.py`, F16) and quantizes it to Q4_K_M with `llama-quantize`. llama.cpp is built in Colab with `cmake --build build --target llama-quantize`. Use `--adapter qlora` to deploy the QLoRA adapter instead.

On the laptop, put `planpath-Q4_K_M.gguf` and `Modelfile` in one folder and run:

```
ollama create planpath -f Modelfile
ollama run planpath --verbose
```

The Modelfile uses the ChatML template, the stop token `<|im_end|>`, temperature 0 and at most 64 new tokens.

## Phase 3: how to score

```
python score.py --phase 3 --models lora qlora unsloth merged
python score.py --phase 3 --models local      # on the laptop, with Ollama running
python score.py --phase 3 --grading-sheet     # hand-graded answers of all Phase 3 models
python score.py --phase 3 --finalize          # final scores, SCOREBOARD.md, differences.md
```

Every model is scored with the same system prompt, greedy decoding (temperature 0), at most 64 new tokens and the same scoring rules as Phase 2. The local model is called through Ollama's OpenAI-compatible API (`http://localhost:11434/v1`); scoring it needs only `pandas`, `requests` and `pyyaml`. Results go to `results/phase3/results_<model>.csv`, with the speed in tokens per second in `meta_<model>.json`. `results/phase3/differences.md` lists the questions where LoRA and QLoRA answer differently and where the laptop model answers differently from the 16-bit merged model.

## Phase 3: models

Private, in the team organization on the Hugging Face Hub:

- LoRA adapter: https://huggingface.co/llm-course-planpath/planpath-lora
- QLoRA adapter: https://huggingface.co/llm-course-planpath/planpath-qlora
- Q4_K_M GGUF file and Modelfile: https://huggingface.co/llm-course-planpath/planpath-gguf
- Base model: `HuggingFaceTB/SmolLM2-1.7B-Instruct` from the Hugging Face Hub

Model weights, GGUF files and tokens are not in Git.

## Repository

```
config.yaml              model names, paths and training settings for every run
train_cpt.py             Phase 2: continued pretraining
train_sft.py             Phase 2: supervised fine-tuning of the small model
train_lora.py            Phase 3: LoRA and QLoRA (--4bit)
train_unsloth.py         Phase 3: QLoRA with Unsloth
merge_and_convert.py     Phase 3: merge the adapter, make the GGUF file
Modelfile                Phase 3: Ollama template and settings
score.py                 scores every model on the test questions (Phase 3: --phase 3, including the local API)
src/                     model loading, chat templates, data preparation, scoring rules
data/cpt/                study plan source tables and cleaned continued-pretraining text (train and held-out)
data/sft_pairs.jsonl     question-answer pairs for fine-tuning (Phase 2 and Phase 3)
tests/test_questions.csv the 30 Phase 1 test questions
results/phase2/          Phase 2 loss curves, perplexity, completions, one results file per model,
                         SFT overlap report and the 50 hand-checked SFT pairs
results/phase3/          cost table files, loss curves, one results file per model, grading sheet,
                         merge check, answer differences
SCOREBOARD.md            all rows from Phases 2 and 3
```

Keys are kept in environment variables or Colab secrets, never in Git. Variable names are listed in `.env.example`.
