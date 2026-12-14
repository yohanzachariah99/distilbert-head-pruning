# Empirical Importance Profiling and Structured Head Pruning in Pretrained Transformer Encoders

An empirical study on **mechanistic interpretability** and **structured model compression**, investigating attention head specialization, redundancy, and inference latency tradeoffs in `distilbert-base-uncased-finetuned-sst-2-english` on the GLUE SST-2 validation benchmark (N = 500).

> Inspired by Michel et al. (2019), *"Are Sixteen Heads Really Better than One?"* (NeurIPS 2019).

---

## Key Empirical Findings

* **Extreme Head Specialization:** Out of 72 total attention heads (6 layers times 12 heads), only a tiny fraction are load-bearing for downstream sentiment classification. Ablating **Layer 3, Head 0** or **Layer 1, Head 11** individually causes the steepest single-head accuracy drop (**-1.40\%**, from 90.80\% to 89.40\%).
* **Redundancy & Regularization Effects:** Over 40\% of attention heads cause zero accuracy degradation when disabled. Notably, ablating **Layer 0, Head 1** or **Layer 1, Head 8** *improves* validation accuracy by **+0.60\%** (90.80\% to 91.40\%), indicating noise/overfitting suppression.
* **Simultaneous 30% Structural Pruning:** Physically slicing out the bottom $30\%$ (21 / 72) least-sensitive heads across all Q, K, V, and Output projection matrices retains **99.78%** of baseline accuracy (**90.6%** vs. **90.80\%**) while achieving a **12.52%** reduction in GPU wall-clock inference latency.

![DistilBERT Attention Head Sensitivity Heatmap](assets/distilbert_head_sensitivity_heatmap.png)

---

## Methodology & Systems Implementation

1. **Hook-Based Activation Ablation:** Rather than relying on deprecated `head_mask` flags, custom PyTorch `register_forward_pre_hook` hooks intercept the concatenated 768-dimensional multi-head output prior to each layer's `out_lin` projection, zeroing out exact 64-dimensional head subspaces ([64h : 64(h+1)]).
2. **Leave-One-Out (LOO) Profiling:** Evaluated all 72 heads independently on a deterministic N=500 subset of GLUE SST-2 (`seed=42`) to compute **ΔAcc(l,h) = Acc_baseline − Acc_masked(l,h)**.
3. **True Structural Weight Slicing:** Unlike soft activation masking (which multiplies zeros without reducing FLOPs), `transformers.pytorch_utils.prune_linear_layer` was used to physically remove pruned rows from `q_lin`, `k_lin`, `v_lin` (`dim=0`) and columns from `out_lin` (`dim=1`), paired with `torch.cuda.synchronize()` latency benchmarking.

---

## Repository Structure

* `distilbert_head_ablation.ipynb`: Complete reproducible PyTorch notebook with all execution outputs.
* `assets/distilbert_head_sensitivity_heatmap.png`: 6 times 12 sensitivity heatmap across layers and heads.
* `results/head_ablation_results.csv`: Raw accuracy and ΔAcc logs for all 72 heads.

## Quickstart

```bash
git clone [https://github.com/](https://github.com/)yohanzachariah99/distilbert-head-pruning.git
cd distilbert-head-pruning
pip install -r requirements.txt
jupyter notebook distilbert_head_ablation.ipynb
