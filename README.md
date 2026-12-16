# LoRA: Low-Rank Adaptation of Large Language Models

A reproducible study of parameter-efficient fine-tuning based on Hu et al. (2021).

**Paper:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.  
**Paper:** https://arxiv.org/abs/2106.09685

## Research question
How do LoRA rank and scaling affect adaptation quality, trainable parameter count, memory use, and training time compared with full fine-tuning?

## Repository status
- [x] Educational LoRA linear-layer implementation
- [ ] Pretrained GPT-2 full-fine-tuning baseline
- [ ] Pretrained GPT-2 LoRA experiment
- [ ] Rank ablations and recorded results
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

## Implementation
`src/lora.py` contains a transparent PyTorch implementation of a LoRA-wrapped linear layer:
`y = Wx + (alpha/r)BAx`. The original weight is frozen; the low-rank matrices A and B are trainable.

## Reproduction protocol
1. Use the same pretrained checkpoint, tokenizer, dataset split, sequence length, optimizer, and seed for both runs.
2. Run full fine-tuning and record trainable parameters, peak allocated GPU memory, wall-clock time, validation loss and perplexity.
3. Run LoRA with ranks 2, 4, 8 and 16; keep the base checkpoint and all other settings fixed.
4. Repeat each configuration with at least three seeds when compute permits.
5. Report mean and standard deviation. Include hardware and software versions.

## Important limitations
The included layer is an educational reference, not a claim that the original paper's full experimental suite has been reproduced. The pretrained-model training pipeline and measured results are still to be added.

## Citation
```bibtex
@inproceedings{hu2022lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and others},
  booktitle={International Conference on Learning Representations},
  year={2022}
}
```
