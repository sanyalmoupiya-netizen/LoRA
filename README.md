# LoRA: Low-Rank Adaptation of Large Language Models

A reproducible study of parameter-efficient fine-tuning based on Hu et al. (2021).

**Paper:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.  
**Paper:** https://arxiv.org/abs/2106.09685

## Research question
How do LoRA rank and scaling affect adaptation quality, trainable parameter count, memory use, and training time compared with full fine-tuning?

## Repository status
- [x] Educational LoRA linear-layer implementation
- [x] GPT-2 full-fine-tuning vs LoRA experiment harness
- [ ] Execute experiments and verify metrics
- [ ] Rank ablations (2, 4, 8, 16) and recorded results
- [ ] Reproduction report

Do not describe this repository as a completed reproduction until the experiments have been run and results recorded.

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the pretrained-model comparison

The script fine-tunes the same pretrained GPT-2 checkpoint twice on WikiText-2: once with all parameters trainable and once with PEFT LoRA adapters. It records trainable parameter counts, elapsed training time, peak CUDA memory (when available), evaluation loss and perplexity.

```bash
python scripts/train_compare.py --model-name gpt2 --limit-samples 1000 --epochs 1 --rank 8
```

For rank ablations, repeat with `--rank 2`, `--rank 4`, `--rank 8` and `--rank 16`. Use the same seed and dataset limits for comparable runs. The output is written to `outputs/comparison.json`.

## Implementation
`src/lora.py` contains a transparent PyTorch implementation of a LoRA-wrapped linear layer:
`y = Wx + (alpha/r)BAx`. The original weight is frozen; the low-rank matrices A and B are trainable.

`scripts/train_compare.py` uses Hugging Face Transformers and PEFT to compare full fine-tuning with LoRA on a pretrained GPT-2 checkpoint. The separate low-rank layer implementation makes the central mathematics inspectable rather than hiding it behind a library call.

## Reproduction protocol
1. Use the same pretrained checkpoint, tokenizer, dataset split, sequence length, optimizer, and seed for both runs.
2. Run full fine-tuning and record trainable parameters, peak allocated GPU memory, wall-clock time, validation loss and perplexity.
3. Run LoRA with ranks 2, 4, 8 and 16; keep the base checkpoint and all other settings fixed.
4. Repeat each configuration with at least three seeds when compute permits.
5. Report mean and standard deviation. Include hardware and software versions.

## Important limitations
The harness is a small-scale reproduction exercise, not the original paper's full experimental suite. The included experiments have not yet been executed or validated on hardware. The educational `LoRALinear` class is a reference implementation; the GPT-2 experiment uses the PEFT library's supported adapter injection.

## Citation
```bibtex
@inproceedings{hu2022lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and others},
  booktitle={International Conference on Learning Representations},
  year={2022}
}
```
