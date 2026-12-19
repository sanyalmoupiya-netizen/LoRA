# LoRA: Low-Rank Adaptation for GPT-2

[![Tests](https://github.com/sanyalmoupiya-netizen/LoRA/actions/workflows/tests.yml/badge.svg)](https://github.com/sanyalmoupiya-netizen/LoRA/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sanyalmoupiya-netizen/LoRA/blob/main/lora-reproduction.ipynb)

A compact, experiment-driven study of **Low-Rank Adaptation (LoRA)** for parameter-efficient fine-tuning. The repository combines a minimal PyTorch implementation, unit tests, a GPT-2 fine-tuning comparison, a LoRA rank ablation, recorded metrics, and an executable Google Colab notebook.

**Reference paper:** Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.

> **Scope and reproducibility note:** This is a small-scale, reproduction-inspired study, not an exact reproduction of every experiment in the paper. The experiments here use GPT-2 and a limited WikiText-2 setup; the original paper evaluates additional models and task-specific datasets. The committed metrics are single-run observations, not multi-seed averages.

## Results at a glance

### Full fine-tuning vs. LoRA (rank 8)

| Metric | Full fine-tuning | LoRA (r = 8) |
|---|---:|---:|
| Trainable parameters | 124,439,808 | 294,912 |
| Trainable fraction | 100% | 0.2364% |
| Training time | 28.25 s | 20.40 s |
| Peak CUDA memory | 2,544.21 MB | 1,072.85 MB |
| Evaluation loss | **3.3635** | 3.7889 |
| Perplexity | **28.89** | 44.21 |

In this recorded run, rank-8 LoRA used **99.76% fewer trainable parameters**, reduced measured peak CUDA memory by approximately **57.8%**, and completed the measured training phase approximately **27.7% faster**. Full fine-tuning achieved better evaluation loss and perplexity. This is an efficiency–quality trade-off in this setup, not evidence that LoRA always has worse quality.

### LoRA rank ablation

| Rank | Trainable parameters | Trainable fraction | Training time | Peak CUDA memory | Eval loss | Perplexity |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 73,728 | 0.0592% | 20.76 s | 1,069.03 MB | 3.8303 | 46.08 |
| 4 | 147,456 | 0.1184% | 20.97 s | 1,070.30 MB | 3.8180 | 45.51 |
| 8 | 294,912 | 0.2364% | 20.40 s | 1,072.85 MB | 3.7889 | 44.21 |
| 16 | 589,824 | 0.4717% | 20.49 s | 1,077.95 MB | **3.7480** | **42.43** |

For the four tested ranks, evaluation loss decreased as rank increased, while trainable parameter count doubled with each rank doubling. Rank 16 performed best among the tested LoRA configurations, but did not match the full fine-tuning baseline. The rank measurements are from one run each; small timing differences should not be over-interpreted.

### Rank-ablation plots

![LoRA rank versus evaluation loss](results/rank_vs_loss.svg)

![LoRA rank versus trainable parameters](results/rank_vs_parameters.svg)

![LoRA rank versus peak CUDA memory](results/rank_vs_memory.svg)

Machine-readable results are available in [results/comparison.json](results/comparison.json) and [results/rank_ablation.json](results/rank_ablation.json). See the [experimental report](REPORT.md) for the setup, interpretation, and limitations.

## How LoRA works

For a pretrained weight matrix \(W_0 \in \mathbb{R}^{d \times k}\), LoRA freezes the original weights and learns a low-rank update:

\[
W = W_0 + \Delta W = W_0 + BA
\]

where \(A \in \mathbb{R}^{r \times k}\), \(B \in \mathbb{R}^{d \times r}\), and \(r \ll \min(d,k)\).

For an input \(x\), the adapted layer computes:

\[
h = W_0x + \frac{\alpha}{r}BAx
\]

The trainable parameter count for this adapted matrix is \(r(k+d)\), rather than \(dk\) for a full weight update. In the educational implementation, \(A\) is initialized with Kaiming uniform initialization and \(B\) is initialized to zero, so the adapter initially contributes zero to the output.

## Repository structure

~~~text
.
├── .github/
│   └── workflows/
│       └── tests.yml              # Run unit tests on pushes and pull requests
├── lora-reproduction.ipynb        # End-to-end Google Colab experiment notebook
├── src/
│   └── lora.py                    # Minimal LoRALinear implementation
├── scripts/
│   └── train_compare.py           # Full fine-tuning and PEFT LoRA experiments
├── tests/
│   └── test_lora.py               # Unit tests
├── results/
│   ├── comparison.json            # Full fine-tuning vs. rank-8 LoRA
│   ├── rank_ablation.json         # LoRA ranks 2, 4, 8, and 16
│   ├── rank_vs_loss.svg
│   ├── rank_vs_parameters.svg
│   └── rank_vs_memory.svg
├── REPORT.md                      # Detailed experimental report
├── requirements.txt
└── README.md
~~~

## Run the project

Python 3.10+ is recommended. A CUDA-capable GPU is recommended for reproducing the recorded memory and timing measurements. The notebook is configured for Google Colab and can be opened using the badge at the top of this page.

### 1. Clone and install

~~~bash
git clone https://github.com/sanyalmoupiya-netizen/LoRA.git
cd LoRA

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

### 2. Run the tests

~~~bash
python -m pytest -q
~~~

### 3. Compare full fine-tuning with LoRA

~~~bash
python scripts/train_compare.py \
  --model-name gpt2 \
  --limit-samples 1000 \
  --epochs 1 \
  --rank 8 \
  --result-file comparison.json
~~~

The result is written to outputs/comparison.json.

### 4. Run the rank ablation

The --only-lora option skips the full fine-tuning baseline for each rank. Each run writes a separate JSON file:

~~~bash
python scripts/train_compare.py --only-lora --rank 2  --result-file rank_2.json
python scripts/train_compare.py --only-lora --rank 4  --result-file rank_4.json
python scripts/train_compare.py --only-lora --rank 8  --result-file rank_8.json
python scripts/train_compare.py --only-lora --rank 16 --result-file rank_16.json
~~~

These files are written under outputs/. The committed results/ directory contains the measurements used in this repository's report and plots.

## Experimental configuration

| Setting | Value |
|---|---|
| Base model | GPT-2 (gpt2) |
| Dataset | WikiText-2 raw (Salesforce/wikitext, wikitext-2-raw-v1) |
| Training subset | Up to 1,000 grouped examples |
| Validation subset | Up to 100 grouped examples |
| Block size | 128 tokens |
| Epochs | 1 |
| Per-device batch size | 2 |
| Gradient accumulation | 4 steps |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| LoRA target module | GPT-2 c_attn projection |
| LoRA dropout | 0.05 |
| LoRA alpha | \(2r\), so \(\alpha/r = 2\) |
| Random seed | 42 |
| Recorded Colab GPU | Tesla T4 |

The training script records trainable and total parameter counts, trainable fraction, training time, peak allocated CUDA memory (when CUDA is available), evaluation loss, and perplexity.

## Implementation notes

- src/lora.py implements LoRALinear around a standard torch.nn.Linear layer, exposing the low-rank computation directly.
- scripts/train_compare.py uses Hugging Face PEFT to adapt GPT-2's fused attention projection, c_attn.
- These are complementary implementations: the first is designed to make the core mathematics inspectable; the second runs a pretrained-model experiment.
- The unit tests check zero-initialized adapter equivalence, frozen base weights, trainable adapter weights, and gradient flow.
- GitHub Actions runs the test suite on pushes and pull requests.

## Limitations and next steps

1. The experiment uses a small WikiText-2 subset and a one-epoch budget; it is not the original paper's full evaluation protocol.
2. Each configuration was run once. At least three seeds and mean ± standard deviation are needed for stronger comparisons.
3. The full fine-tuning and LoRA results reflect this particular data budget, optimizer setup, target-module choice, and runtime.
4. Only GPT-2's c_attn projection is adapted in the PEFT experiment.
5. Rank 16 is only the best of the four ranks tested here; it is not a universal optimum.
6. Runtime and memory measurements depend on hardware and software versions.

Useful follow-up experiments include multi-seed runs, longer training budgets, separate learning-rate tuning, and comparisons across target modules.

## References

- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- [Microsoft's reference LoRA implementation](https://github.com/microsoft/LoRA).
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/index).
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index).

## Citation

~~~bibtex
@inproceedings{hu2022lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle={International Conference on Learning Representations},
  year={2022}
}
~~~
