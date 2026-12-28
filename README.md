# E000092 — Can a fixed Walsh-Hadamard transform replace the attention output projection of a small character GPT? Dense, Walsh-Hadamard, random orthogonal and identity projections with tuned baselines

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000092 |
| Techniques | Walsh-Hadamard transform, attention output projection, fixed random orthogonal control, equivalence testing (TOST), AdamW, independent tuning draws per arm |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered equivalence design with two controls (fixed random orthogonal, no mixing), 20 seeds per arm and 12 independent tuning trials of 3 seeds per arm: the Walsh-Hadamard replacement costs 0.0207 nats/char [+0.0132, +0.0282] against the dense projection while removing 64 512 trainable parameters (65 536 to 1 024 in the 4 output projections); The controls show that the output mixing carries little in this model: no mixing at all is only 0.0099 nats/char worse than the dense projection (d -0.87) and a random orthogonal matrix is indistinguishable from it (0.0049 [-0.0025, +0.0122]), a cheap lesson for efficient-transformer ideas that replace the output projection; Reports the unfavourable result for the Walsh-Hadamard transform honestly: it is the worst of the four arms and not equivalent to the random orthogonal matrix, so the structure of the transform is not what carries any benefit / − The primary test is inconclusive rather than a refutation: the point estimate +0.0207 sits just beyond the 0.02 margin and the 95% interval [+0.0132, +0.0282] straddles it, so a margin of 0.03 would have given equivalence; One character corpus, one width (d_model 128), 4 layers and 1 500 steps, about 0.84 million parameters; the cited preprint reports 124M to 1.3B parameters, so nothing here says that the replacement works or fails at scale; The transform runs as a dense matmul, so no speed-up is measured (16 to 17 s per run in every arm) and the saving is parameters only; the scale initialization of the fixed arms was not tuned |
| Potential benefits | Shows what a controlled small-scale test of a structured output projection looks like and warns that the dense projection is nearly replaceable even by no mixing at this scale; it does not support adopting the Walsh-Hadamard replacement at this scale |
| Processing time | 01:03:43 |
| Conclusion | H1 is not supported: replacing the dense attention output projection of the character GPT by a fixed Walsh-Hadamard transform with learned per-channel scale and shift costs 0.0207 nats/char [95% CI +0.0132, +0.0282; 90% CI +0.0145, +0.0270] (test loss 1.6589 against 1.6382, 20 seeds, each arm tuned with 12 independent trials of 3 tuning seeds), the TOST for equivalence within 0.02 nats/char fails (p = 0.58) and the 95% interval does not lie beyond the margin either, so the result is inconclusive with the point estimate just outside the margin. The controls change the reading: the Walsh-Hadamard arm is the worst of the four, 0.0158 [+0.0084, +0.0233] above a fixed random orthogonal matrix (inconclusive, Holm p = 0.13) and 0.0108 [+0.0034, +0.0182] above no mixing at all (equivalent within the margin, Holm p = 0.016); the dense projection is only 0.0099 [0.0026, 0.0173] better than no mixing (d -0.87) and 0.0049 [-0.0025, +0.0122] better than the random matrix (not distinguishable). So in this small model the output mixing carries little: the 64 512 parameters saved (the projections of the 4 blocks drop from 65 536 to 1 024 trainable parameters, 7.7% of the model) cost 0.01 to 0.02 nats/char, and the structured Walsh-Hadamard choice is not better than a random orthogonal one. The training time is the same (16 to 17 s per run) because the transform is run as a dense matmul. My expectation was wrong in two ways: I thought equivalence more likely than not, and that the identity control would be clearly worse than the mixing arms; no run diverged (80 final runs). |
| Concluded on | 2026-12-26 |
| Fields that may benefit | transformers, structured layers |
| Relevance at conclusion | 2.15N 1.5 · E 3 · R 3 · T 1.25 · A 1 · C 3 |
| Relevance at last commit | 2.15N 1.5 · E 3 · R 3 · T 1.25 · A 1 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25664466](https://doi.org/10.5281/zenodo.25664466) (all versions); v1.0.1: [10.5281/zenodo.25701703](https://doi.org/10.5281/zenodo.25701703); v1.0.0: [10.5281/zenodo.25664467](https://doi.org/10.5281/zenodo.25664467) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000092](https://huggingface.co/datasets/Vigomba/experimentsAI-E000092) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.28 to 2.15 (N 2.0 to 1.5). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.15 · ERS at last commit: 2.15 · Total processing time: 01:03:42 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000092` before the first tuning run.

## 1. Intention and hypothesis

A March 2026 preprint proposes replacing the dense output projection of multi-head attention by a fixed (parameter-free) Walsh-Hadamard transform followed by a learnable per-channel affine rescaling, which replaces d² weights by 2d, removes about a quarter of the attention parameters per block and keeps cross-head mixing through an orthogonal, norm-preserving map [1]. The searches of 2026-12-25 found that paper at 124M to 1.3B parameters and no small-scale replication with tuned baselines, seeds and controls; related work uses a Hadamard transform before the output projection only to help quantization, fused into existing weights [2], and shows that frozen random attention coefficients can be competitive [3]. This experiment tests the claim at the scale of this repository, with two controls that separate "structured" from "any fixed mixing": a fixed random orthogonal matrix and no mixing at all.

- **Model (full precision, as E000029):** character GPT, 4 layers, d_model 128, 4 heads, context 128, dropout 0.1, Tiny Shakespeare character level (90% / 5% / 5% contiguous split). Only the attention output projection of every block changes.
- **Arms (4):** `dense` (Linear d × d without bias, 16 384 trainable parameters per block; the reference); `wht` (fixed orthonormal Walsh-Hadamard matrix of size 128 applied to the concatenated head outputs, then learned per-channel scale and shift, 256 trainable parameters per block); `rand` (the same with a fixed Haar-random orthogonal matrix drawn from the model seed); `ident` (no mixing: scale and shift only). The scale starts at 0.02·√128, the standard deviation a dense projection with weights N(0, 0.02²) produces, and the shift at 0; the fixed matrix is a buffer, not a parameter.
- **Training and tuning:** AdamW, batch 64, 1 500 steps, 5% warm-up and cosine to 10%, bf16 autocast; weight decay on the matrices inside the blocks only; **12 independent random-search trials per arm** (own random stream per arm; lr log-U[1e-4, 1e-2], weight decay log-U[1e-3, 0.3], beta2 U[0.9, 0.999]), each trial trained with the 3 tuning seeds 1000 to 1002 for the same 1 500 steps as the final runs and scored by the mean validation loss; the arm's best trial is used for **20 final seeds** (0 to 19), test loss in nats per character after the last step. A diverged run is scored 10.0 and counted.
- **Primary (one test, no correction):** `wht` − `dense` test loss; Welch-Satterthwaite; TOST with margin 0.02 nats/char (α = 0.05, the 90% interval inside (−0.02, +0.02)) → *equivalent*; 95% interval entirely beyond ±0.02 → *difference*; otherwise *inconclusive*. **H1** is supported only by the equivalence. (The margin is 0.02 nats/char, about twice the seed-to-seed standard deviation of 0.010 measured in E000029 at d_model 128.)
- **Secondary (Holm over 2, same classification and margin):** `wht` − `rand` (is the structured transform better than any fixed orthogonal mixing) and `wht` − `ident` (does mixing matter).
- **Exploratory (uncorrected):** `dense` − `ident`, `dense` − `rand`, `rand` − `ident`, trainable projection parameters (65 536 against 1 024 over the 4 blocks), seconds per run, divergences.
- **Expectation written before the run:** the dense projection can learn any mixing, so I expect it to be at least as good as the Walsh-Hadamard one; with a margin of 0.02 nats/char and 20 seeds I think the equivalence is more likely than not (the preprint reports no accuracy loss at larger scale, which I have not verified) but not certain at 1 500 steps; I expect the identity control to be clearly worse than the mixing arms, and `rand` to be close to `wht`.
- **Disclosure:** after the pre-registration commit and before any tuning or final run I ran a 100-step speed test of each arm (one fixed untuned configuration; losses 2.55, 2.56, 2.55 and 2.54 for dense, wht, rand and ident, not used for any decision; logged and counted) and I had tested the analysis on synthetic data; I know the E000029 full-precision results (loss about 1.63 at d_model 128, seed standard deviation 0.010), which fixed the margin.
- **Literature (two real searches, 2026-12-25):** the Hadamard output-projection preprint [1] (large models, no controls seen in the snippets), QuaRot's rotation for quantization [2], frozen random attention [3], and a small-scale study of redundant projections on character-level Tiny Shakespeare whose title and identifier I did not retrieve; no tuned small-scale replication with random-orthogonal and identity controls was found.

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (about 1.1 MB, downloaded on first use), character level, 90% / 5% / 5% contiguous train / validation / test split; tuning uses the validation part, final runs the test part; the batches are random windows of 129 characters.

### 2.2 Model and schedule
As described above (`src/model.py`, `src/main.py`); the Walsh-Hadamard matrix is the Sylvester construction normalised by 1/√128 and applied as a dense matmul on the GPU in these runs (its analytic cost is n·log2 n additions, not measured here).

### 2.3 Reproduce
```bash
cd experiments/E000092-wht-attention-projection
uv sync --frozen && bash scripts/reproduce.sh
```
Tiny Shakespeare is downloaded on first use (about 1.1 MB).

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 80 final runs (20 seeds in each of 4 arms), 0 diverged; tuned configurations in `configs/best_*.yaml`.

### 3.1 Test loss by arm, primary and secondary tests

| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged |
|---|---|---|---|---|---|
| dense | 20 | 1.6382 ± 0.0116 | [1.6328, 1.6437] | 16 | 0 |
| wht | 20 | 1.6589 ± 0.0119 | [1.6534, 1.6645] | 17 | 0 |
| rand | 20 | 1.6431 ± 0.0114 | [1.6378, 1.6484] | 17 | 0 |
| ident | 20 | 1.6482 ± 0.0113 | [1.6429, 1.6534] | 17 | 0 |

**Primary:** wht - dense = +0.0207 nats/char (95% CI [+0.0132, +0.0282], 90% CI [+0.0145, +0.0270], Welch df 38.0, p(TOST) = 0.5765): **inconclusive**.
H1 (|wht - dense| < 0.02 nats/char, TOST): **not supported**

Secondary (Holm over 2 on the TOST p-values; classification with the Holm-adjusted p)

| Comparison | Δ (nats/char) | 95% CI | 90% CI | Cohen's d | p (TOST) | p (TOST, Holm) | result |
|---|---|---|---|---|---|---|---|
| wht - rand | +0.0158 | [+0.0084, +0.0233] | [+0.0096, +0.0220] | +1.36 | 0.1327 | 0.1327 | inconclusive |
| wht - ident | +0.0108 | [+0.0034, +0.0182] | [+0.0046, +0.0170] | +0.93 | 0.008229 | 0.01646 | equivalent (TOST, margin 0.02) |

Exploratory (uncorrected)

| Comparison | Δ (nats/char) | 95% CI | Cohen's d | p (two-sided) |
|---|---|---|---|---|
| dense - ident | -0.0099 | [-0.0173, -0.0026] | -0.87 | 0.009259 |
| dense - rand | -0.0049 | [-0.0122, +0.0025] | -0.42 | 0.1869 |
| rand - ident | -0.0051 | [-0.0123, +0.0022] | -0.45 | 0.1671 |

Trainable parameters of the attention output projections of the 4 blocks: dense 65 536, wht / rand / ident 1 024 (scale and shift per channel).


**Reading by the pre-registered rule:** the primary test is **inconclusive** (wht − dense = +0.0207 nats/char, the 90% interval [+0.0145, +0.0270] is not inside (−0.02, +0.02) and the 95% interval [+0.0132, +0.0282] is not beyond the margin), so H1 is **not supported**. Secondary: wht against the random orthogonal matrix inconclusive, wht against no mixing equivalent. The expectation written before the run was wrong in two places: I thought equivalence more likely than not, and that the identity control would be clearly worse than the mixing arms.

### 3.2 Exploratory comparisons (uncorrected)
- No mixing costs 0.0099 nats/char against the dense projection (95% CI [−0.0173, −0.0026], d −0.87); the random orthogonal matrix is indistinguishable from the dense projection (−0.0049 [−0.0122, +0.0025]) and from no mixing (−0.0051 [−0.0123, +0.0022]).
- The Walsh-Hadamard transform is the worst of the four arms; the trainable parameters of the 4 output projections fall from 65 536 to 1 024 (64 512 fewer, 7.7% of the model).
- Seconds per run: dense 16, the three fixed arms 17: the transform is a dense matmul here, so there is no speed-up.
- Tuned weight decay differs a lot between arms (dense 0.013, ident 0.025, wht 0.069, rand 0.219) and validation losses of the best trials are 1.4879, 1.4929, 1.5000 and 1.4895 (dense, ident, wht, rand), so the ordering is already visible in tuning.

#### Exploratory and unexpected findings
- At this scale the output mixing matters little (0.01 nats/char between none and dense) and the transform's structure does not help against a random orthogonal matrix, which suggests the claim of the cited preprint, if it holds, needs scale or a mechanism not present in a 0.84M model.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 20 final seeds vary the initialization (and, for `rand`, the fixed orthogonal matrix), the order of the training batches and the dropout masks; the data split is the fixed contiguous Tiny Shakespeare split (there is no random train/validation/test split to vary), so the intervals do not cover other corpora or other splits. The tuning seeds vary the initialization and batches on the validation part.
- **Tuning.** Every arm has its own 12 independent tuning draws (random-search trials) with 3 tuning seeds at the final length, so the budget is equal; with 12 trials the tuned optimum is noisy and a few thousandths of a nat of the difference may come from tuning; every arm tunes the same three hyperparameters and the ranges were set for the dense model (E000029).
- **Equivalence margin.** 0.02 nats/char was fixed from E000029's seed standard deviation before the runs; it is a choice, and a different margin gives a different verdict.
- **Learned scale and shift.** The scale initialization (0.02·√d) is not tuned; a different initialization could favour or disfavour the fixed arms.
- **Scale.** About 0.8 million parameters, 1 500 steps, one corpus, one width, one position of the replacement (all blocks); the cited preprint reports 124M to 1.3B parameters; no claim about larger models.
- **Multiple comparisons.** One confirmatory test; the two secondary comparisons are Holm-adjusted; the rest are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Full-precision weights only; the ternary case and the Walsh-Hadamard replacement of other matrices (qkv, MLP) are not tested.
- **Results-time caveats.** The primary result is inconclusive with the point estimate just beyond the margin (a margin of 0.03 would have given equivalence); the transform is a dense matmul so no speed is measured; one corpus, one width, 1 500 steps.

### 3.5 Findings registered
- **F-182 (null):** Walsh-Hadamard against dense +0.0207 nats/char [+0.0132, +0.0282]; equivalence within 0.02 not shown, inconclusive.
- **F-183 (positive):** no mixing costs only 0.0099 [0.0026, 0.0173] and a random orthogonal matrix is indistinguishable from dense, with 64 512 fewer trainable parameters.
- **F-184 (negative):** the Walsh-Hadamard transform is the worst of the four, 0.0158 [+0.0084, +0.0233] above a random orthogonal matrix.

## 4. Paper draft

**Abstract.** A 2026 preprint proposes replacing the dense attention output projection by a fixed Walsh-Hadamard transform with a learned per-channel affine rescaling. We tested the claim at small scale: a 4-layer character GPT (d_model 128) trained on Tiny Shakespeare with four output projections (dense, Walsh-Hadamard, fixed random orthogonal, identity), each tuned with 12 independent trials of 3 tuning seeds and run with 20 final seeds. The Walsh-Hadamard model is 0.0207 nats/char [95% CI 0.0132, 0.0282] worse than the dense one, so equivalence within 0.02 nats/char is not shown (TOST p = 0.58; inconclusive, claim not supported). The controls are informative: the identity (no mixing) is only 0.0099 worse than dense, the random orthogonal matrix is indistinguishable from dense, and the Walsh-Hadamard transform is the worst of the four. The saving is 64 512 trainable parameters (7.7% of the model) with no measured speed-up. Scope is one corpus, one width and 1 500 steps.

**Discussion.** The claim that a fixed Walsh-Hadamard transform can replace the dense attention output projection is not supported at this scale: the loss is 0.0207 nats/char higher, just beyond the pre-set margin, and the controls show that mixing carries little here and that the Walsh-Hadamard structure is no better than a random orthogonal matrix. The test is inconclusive rather than a refutation, and it concerns a 0.84M-parameter model, not the 124M to 1.3B of the preprint.

**Conclusion.** Equivalence within 0.02 nats/char is not shown (inconclusive, H1 not supported); the saving is 64 512 parameters with no speed-up.

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a published idea tested with new controls at small scale, scored 2.0; E: anchor 3 is |d| >= 0.5 with p < 0.05 or equivalence and anchor 5 needs 10 seeds and 2+ datasets; 20 seeds and informative contrasts but an inconclusive primary and one dataset, scored 3.0; A: "gain only in a narrow toy setting" = 1; no gain to adopt, scored 1.0; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·1.5 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.0 = 0.375 + 0.750 + 0.450 + 0.125 + 0.150 + 0.300 = 2.150. ERS = **2.15** (N 1.5, E 3.0, R 3.0, T 1.25, A 1.0, C 3.0). Re-scored on 2026-12-27 (was 2.28): N novelty 2.0 to 1.5.0, E 3.0, R 3.0, T 1.25, A 1.0, C 3.0; 2.275 rounded half-up).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | The two 2026-12-26 searches (snippet-level) found the preprint that proposes the Walsh-Hadamard output projection at 124M to 1.3B parameters, QuaRot's fused rotation and frozen random attention, but no small-scale tuned test with random-orthogonal and identity controls: a published idea tested with new controls, not a new method. Re-scored on 2026-12-27 from 2.0 to 1.5: the justification itself calls the replacement a published idea tested with new controls, not a new method, so it sits between the anchor for a known method (1) and a documented new combination. |
| E evidence | 3.0 | The pre-registered equivalence is not shown (+0.0207 nats/char [+0.0132, +0.0282], TOST p = 0.58) with 20 seeds, 4 arms and equal tuning; the secondary and exploratory contrasts are informative (d 0.4 to 1.4) but the verdict is inconclusive, on one corpus and one width. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 17d66d3c); one-command script; Tiny Shakespeare download only; 01:03:42 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small character model; no application. |
| A applicability | 1.0 | Practical value is a caution: at this scale the Walsh-Hadamard output projection saves 64 512 parameters (7.7% of the model) for 0.02 nats/char with no speed-up, and even no mixing costs only 0.01, so there is no gain to adopt. |
| C timeliness | 3.0 | Efficient attention projections and structured or fixed linear layers are active topics, with a March 2026 preprint on this exact replacement among the papers returned by the searches. |

Search queries: "Hadamard transform replaces attention output projection o_proj fixed orthogonal mixing language model parameter reduction"; "fixed random orthogonal matrix versus learned projection transformer attention output projection ablation small character-level language model".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000086 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.10 |
| E000088 | 1.5 | 1.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 1.73 |
| E000089 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.23 |
| E000090 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.80 |
| E000091 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.68 |
| **E000092 (this)** | 1.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |

- WARN: R: sentence identical to E000086: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Aggarwal and Kumar (2026), Rethinking Attention Output Projection: Structured Hadamard Transforms for Efficient Transformers (arXiv:2603.08343).
2. Ashkboos et al. (2024), QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs (arXiv:2404.00456).
3. MixiT, transformers with frozen random attention coefficients (arXiv:2506.01115).
4. E000029, E000013 (this repository), parents.
