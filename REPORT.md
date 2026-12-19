# Experimental Report: LoRA on GPT-2

## 1. Objective

This project studies parameter-efficient fine-tuning using Low-Rank Adaptation (LoRA). It compares a full fine-tuning baseline with LoRA on GPT-2 and measures how the LoRA rank affects trainable parameter count, training time, peak CUDA memory and validation performance.

This is a small-scale reproduction-inspired experiment. It is not an exact reproduction of the full LoRA paper.

## 2. Method

For a pretrained matrix (W_0 \in \mathbb{R}^{d\times k}), LoRA parameterizes the update as:

\[
W = W_0 + BA,
\quad A \in \mathbb{R}^{r\times k},
\quad B \in \mathbb{R}^{d\times r}.
\]

The forward pass is:

\[
h = W_0x + \frac{\alpha}{r}BAx.
\]

The original matrix is frozen and only A and B are optimized. The additional trainable parameter count for this matrix is (r(k+d)). The educational implementation initializes A with Kaiming uniform initialization and B with zeros, making the initial adapter update zero.

The GPT-2 experiment uses Hugging Face PEFT and targets the fused attention projection named `c_attn`.

## 3. Experimental setup

| Setting | Value |
|---|---|
| Base model | GPT-2 (`gpt2`) |
| Dataset | WikiText-2 raw (`Salesforce/wikitext`) |
| Training subset | Up to 1,000 grouped examples |
| Validation subset | Up to 100 grouped examples |
| Block size | 128 tokens |
| Epochs | 1 |
| Per-device batch size | 2 |
| Gradient accumulation | 4 |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Optimizer | Trainer default (AdamW) |
| Seed | 42 |
| LoRA target | `c_attn` |
| LoRA dropout | 0.05 |
| LoRA alpha | (2r), hence alpha/r = 2 |
| LoRA ranks | 2, 4, 8, 16 |

The reported measurements are from a single Colab runtime. The committed Colab notebook records a Tesla T4 GPU for the run. Results are still single-run measurements and may vary across environments.

## 4. Full fine-tuning vs. LoRA

| Metric | Full fine-tuning | LoRA (r=8) |
|---|---:|---:|
| Trainable parameters | 124,439,808 | 294,912 |
| Total parameters | 124,439,808 | 124,734,720 |
| Trainable fraction | 1.0000 | 0.002364 |
| Training time | 28.2458 s | 20.4006 s |
| Peak CUDA memory | 2,544.21 MB | 1,072.85 MB |
| Evaluation loss | 3.3635 | 3.7889 |
| Perplexity | 28.8908 | 44.2090 |

Relative to the full fine-tuning run, rank-8 LoRA:
- uses approximately 99.76% fewer trainable parameters;
- uses approximately 57.8% less measured peak CUDA memory;
- completes the measured training phase approximately 27.7% faster;
- has worse evaluation loss and perplexity in this run.

The result illustrates a practical efficiency–quality trade-off under this limited training budget. It does not show that LoRA is inherently lower quality; training budget, target modules, hyperparameters, data and task all matter.

## 5. Rank ablation

| Rank | Trainable parameters | Trainable fraction | Training time (s) | Peak CUDA memory (MB) | Eval loss | Perplexity |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 73,728 | 0.000592 | 20.7586 | 1,069.03 | 3.83035 | 46.0785 |
| 4 | 147,456 | 0.001184 | 20.9714 | 1,070.30 | 3.81800 | 45.5131 |
| 8 | 294,912 | 0.002364 | 20.4006 | 1,072.85 | 3.78893 | 44.2090 |
| 16 | 589,824 | 0.004717 | 20.4875 | 1,077.95 | 3.74795 | 42.4340 |

### Observations

1. Trainable parameter count doubles whenever rank doubles, as expected for a fixed set of adapted projections.
2. Evaluation loss decreases monotonically across the tested ranks: 3.83035 → 3.81800 → 3.78893 → 3.74795.
3. Perplexity follows the same direction, with rank 16 producing the best result among the tested LoRA configurations.
4. Peak memory rises only slightly across ranks in these measurements (about 9 MB from rank 2 to rank 16).
5. Training time is broadly similar across the four LoRA ranks; differences of fractions of a second should not be over-interpreted.

## 6. Discussion

The rank sweep suggests that, for this particular GPT-2/WikiText-2 setup and short training budget, increasing adapter capacity from rank 2 to rank 16 improves validation language-modeling performance. The improvement comes with a proportional increase in trainable adapter parameters, while measured memory and runtime remain close.

The full fine-tuning baseline still has lower evaluation loss than all LoRA runs. A reasonable next experiment would increase the training budget and repeat each configuration with multiple random seeds. It would also be useful to compare target modules and tune learning rates separately for full fine-tuning and LoRA.

## 7. Limitations

- This uses a small WikiText-2 subset and one epoch, not the original paper's full GPT-2 evaluation protocol.
- The original GPT-2 experiments in the paper used task-specific datasets including E2E, WebNLG and DART and report results over multiple seeds.
- Each configuration here was run once; no confidence intervals or standard deviations are available.
- Timing and memory measurements depend on the Colab GPU allocation and runtime state.
- Only GPT-2's `c_attn` projection is adapted in the PEFT experiment.
- The exact hardware model was not captured in the provided output.

## 8. Conclusion

The experiment demonstrates the central practical benefit of LoRA: a large reduction in trainable parameters and lower measured memory use compared with full fine-tuning. In this small-scale setup, rank 16 gave the best validation loss among the tested LoRA ranks, while full fine-tuning remained better on evaluation loss. The results support a trade-off between adaptation capacity and parameter efficiency, but further multi-seed and larger-scale experiments are required for robust conclusions.

## 9. References

- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.
- [Microsoft LoRA implementation](https://github.com/microsoft/LoRA).
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/index).
