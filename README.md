# LoRA: Low-Rank Adaptation for GPT-2

A hands-on PyTorch and Hugging Face PEFT study of **parameter-efficient fine-tuning (PEFT)**. This repository includes a readable LoRA layer, a GPT-2 experiment comparing full fine-tuning with LoRA, and a rank ablation on WikiText-2.

**Research paper:** Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.

> **Scope:** This is a small-scale experimental study inspired by the paper. It is not an exact reproduction of the paper's full GPT-2 experiments, which used task-specific datasets such as E2E, WebNLG and DART. Our experiments use GPT-2 and a limited WikiText-2 setup.

## Key results

The experiment compares full fine-tuning against LoRA at rank 8, then evaluates LoRA ranks 2, 4, 8 and 16. All reported values below are from the runs recorded in this repository.

### Full fine-tuning vs. LoRA (rank 8)

| Metric | Full fine-tuning | LoRA (r=8) |
|---|---:|---:|
| Trainable parameters | 124,439,808 | 294,912 |
| Trainable fraction | 100% | 0.2364% |
| Training time | 28.25 s | 20.40 s |
| Peak CUDA memory | 2,544.21 MB | 1,072.85 MB |
| Evaluation loss | **3.3635** | 3.7889 |
| Perplexity | **28.89** | 44.21 |

In this run, LoRA used **99.76% fewer trainable parameters**, reduced measured peak CUDA memory by **57.8%**, and completed training **27.7% faster**. Full fine-tuning achieved lower evaluation loss and perplexity, so this run shows an efficiency–quality trade-off rather than equal model quality.

### LoRA rank ablation

| Rank | Trainable parameters | Trainable fraction | Training time | Peak CUDA memory | Eval loss | Perplexity |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 73,728 | 0.0592% | 20.76 s | 1,069.03 MB | 3.8303 | 46.08 |
| 4 | 147,456 | 0.1184% | 20.97 s | 1,070.30 MB | 3.8180 | 45.51 |
| 8 | 294,912 | 0.2364% | 20.40 s | 1,072.85 MB | 3.7889 | 44.21 |
| 16 | 589,824 | 0.4717% | 20.49 s | 1,077.95 MB | **3.7480** | **42.43** |

**Observation:** Within these four runs, evaluation loss decreases as rank increases, while the number of trainable parameters grows linearly. Rank 16 is the best-performing tested LoRA configuration by evaluation loss, but it still does not match the full fine-tuning baseline. The measured memory differences between LoRA ranks are small.

These are single-run measurements on one Colab runtime, not multi-seed averages. Runtime and memory can vary with the assigned GPU, software versions and environment load. Treat small timing differences as indicative, not statistically significant.

Machine-readable results:
- [Full fine-tuning vs. LoRA results](results/comparison.json)
- [LoRA rank ablation results](results/rank_ablation.json)
- [Experimental report and limitations](REPORT.md)

## Method

For a pretrained weight matrix (W_0 \in \mathbb{R}^{d\times k}), LoRA freezes (W_0) and learns a low-rank update:

\[
W = W_0 + \Delta W = W_0 + BA
\]

where (A \in \mathbb{R}^{r\times k}), (B \in \mathbb{R}^{d\times r}), and (r \ll \min(d,k)).

For an input (x), the adapted layer computes:

\[
h = W_0x + \frac{\alpha}{r}BAx
\]

The base weights remain frozen. The trainable parameter count for this adapted matrix is (r(k+d)), rather than (dk) for a full update. In the educational implementation, A is initialized with Kaiming uniform initialization and B is initialized to zero, so the adapter initially contributes zero to the output.

## Repository structure

```text
.
├── src/
│   └── lora.py                 # Readable LoRALinear implementation
├── scripts/
│   └── train_compare.py        # Full fine-tuning / PEFT LoRA experiment
├── tests/
│   └── test_lora.py            # Unit tests for initialization and gradients
├── results/
│   ├── comparison.json         # Full fine-tuning vs. rank-8 LoRA
│   └── rank_ablation.json      # LoRA ranks 2, 4, 8 and 16
├── README.md
├── REPORT.md
└── requirements.txt
```

## Run the experiments

Python 3.10+ is recommended. A CUDA-capable GPU is recommended for memory measurements and faster training.

### 1. Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run tests

```bash
python -m pytest -q
```

### 3. Full fine-tuning vs. LoRA

```bash
python scripts/train_compare.py \
  --model-name gpt2 \
  --limit-samples 1000 \
  --epochs 1 \
  --rank 8 \
  --result-file comparison.json
```

### 4. Run LoRA rank ablations

The `--only-lora` option avoids repeating the full fine-tuning baseline. Each run writes to a separate JSON file.

```bash
python scripts/train_compare.py --only-lora --rank 2  --result-file rank_2.json
python scripts/train_compare.py --only-lora --rank 4  --result-file rank_4.json
python scripts/train_compare.py --only-lora --rank 8  --result-file rank_8.json
python scripts/train_compare.py --only-lora --rank 16 --result-file rank_16.json
```

The script uses:
- Base model: `gpt2`
- Dataset: `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`
- Sequence/block size: 128 tokens
- Training subset: up to 1,000 grouped training examples
- Validation subset: up to 100 grouped validation examples
- Epochs: 1
- Per-device batch size: 2
- Gradient accumulation: 4 steps
- Learning rate: 5e-5
- Weight decay: 0.01
- LoRA target module: GPT-2 `c_attn` projection
- LoRA dropout: 0.05
- LoRA alpha: (2r), so (alpha/r=2)
- Random seed: 42

The script records trainable/total parameter counts, trainable fraction, wall-clock training time, peak allocated CUDA memory when CUDA is available, evaluation loss and perplexity.

## Implementation notes

- `src/lora.py` implements LoRA around a standard `torch.nn.Linear` layer without relying on PEFT for the core mathematics.
- `scripts/train_compare.py` uses Hugging Face PEFT to inject LoRA into GPT-2's fused attention projection (`c_attn`). GPT-2 uses a Conv1D-style projection, which PEFT supports.
- The two implementations serve different purposes: one makes the low-rank operation easy to inspect; the other runs a practical pretrained-model experiment.
- The training script supports `--only-lora` and `--result-file` so rank sweeps do not needlessly repeat full fine-tuning or overwrite prior rank outputs.

## Limitations and next experiments

1. The WikiText-2 setup is a compact language-modeling experiment, not the original paper's task-specific GPT-2 evaluation.
2. Each configuration was run once. Repeat with at least three seeds and report mean ± standard deviation before making strong claims.
3. The subset and one-epoch budget are intentionally small; longer training and larger subsets may change the quality comparison.
4. This implementation targets GPT-2's attention projection only. It does not sweep every possible target-module configuration.
5. The current results do not establish that a particular rank is universally optimal. Rank 16 is only the best among the four tested values in this setup.

## References

- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- [Microsoft's reference LoRA implementation](https://github.com/microsoft/LoRA).
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/index).
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index).

## Citation

```bibtex
@inproceedings{hu2022lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle={International Conference on Learning Representations},
  year={2022}
}
```

## Rank-ablation visualizations

![LoRA rank vs evaluation loss](results/rank_vs_loss.svg)

![LoRA rank vs trainable parameters](results/rank_vs_parameters.svg)

![LoRA rank vs peak CUDA memory](results/rank_vs_memory.svg)
