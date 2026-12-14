# Scoreboard

Same 30 Phase 1 test questions for every row; greedy decoding (temperature 0), max 64 new tokens; the same scoring rule (exact match, or hand grading 1 / 0.5 / 0 by two graders).

Phase 3 model: HuggingFaceTB/SmolLM2-1.7B-Instruct.

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---|---|---|---|
| 2 | Small model (GPT-2 small), base | No training | 3.3% | 0% | — | — |
| 2 | Small model + continued pretraining | Full fine-tuning | 0.0% | 0% | not recorded | 26 s |
| 2 | Small model + continued pretraining + SFT | Full fine-tuning | 20.0% | 0% | not recorded | 65 s |
| 3 | Larger model, zero-shot | No training | 16.7% | 67% | — | — |
| 3 | Larger model, 3-shot prompt | No training | 33.3% | 67% | — | — |
| 3 | Larger model + SFT | LoRA (16-bit base) | 30.0% | 33% | 4.62 GB | 5.3 min |
| 3 | Larger model + SFT | QLoRA (4-bit base) | 25.0% | 33% | 3.14 GB | 6.9 min |
| 3 | Larger model + SFT | QLoRA with Unsloth | 21.7% | 33% | 4.85 GB | 4.5 min |
| 3 | Best model, Q4_K_M GGUF on a laptop | Local deployment | 25.0% | 33% | — | — |

Phase 3 hand-graded answers: 42; the two graders agreed at first on 36 of 42 (86%).
Phase 2 training time is the Trainer's recorded run time on a Tesla T4; Phase 2 peak GPU memory was not recorded.

## Phase 3 training cost

| Run | Trainable parameters | Peak GPU memory | Training time | Steps | Adapter size | Best validation loss | GPU |
|---|---|---|---|---|---|---|---|
| LoRA (16-bit base) | 18,087,936 (1.046%) | 4.62 GB | 5.3 min | 144 | 69.0 MB | 0.3586 | Tesla T4 |
| QLoRA (4-bit base) | 18,087,936 (1.046%) | 3.14 GB | 6.9 min | 144 | 69.0 MB | 0.3586 | Tesla T4 |
| QLoRA with Unsloth | 18,087,936 (1.046%) | 4.85 GB | 4.5 min | 144 | 69.0 MB | 0.3591 | Tesla T4 |

## Local deployment

- Adapter merged into the fp16 base: lora; merged answers equal adapter answers on 29 of 30 test questions
- Merged 16-bit model: 3264.2 MB; Q4_K_M GGUF: 1006.7 MB
- Laptop speed: 4.48 tokens/s over the 30 questions

## Phase 2 detail (as reported in Phase 2)

| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) | Notes |
|---|---|---|---|---|---|
| Small model, base | 9.83 | 3.3% | 0% | 0.69 | GPT-2 small (124M parameters) |
| + continued pretraining | 2.67 | 0.0% | 0% | 0.68 | 3 passes (best: pass 3), learning rate 5e-05 |
| + SFT | 2.83 | 20.0% | 0% | 0.20 | 766 training pairs + 85 validation pairs |

Hand-graded answers: 21; the two graders agreed at first on 19 of 21 (90%).
