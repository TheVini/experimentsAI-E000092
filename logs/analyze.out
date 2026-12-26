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
