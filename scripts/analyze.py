"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: test loss (nats/char) after 1500 steps, 20 seeds per arm; a diverged run is scored 10.0 and counted.
Primary (one test, no correction): wht - dense. Welch-Satterthwaite; TOST with margin 0.02 nats/char (alpha 0.05, i.e. 90% CI inside (-0.02, +0.02)) -> 'equivalent' (H1 supported);
  95% CI entirely above +0.02 or below -0.02 -> 'difference'; otherwise 'inconclusive'.
Secondary (Holm over 2, same classification with the same margin): wht - rand and wht - ident (does the structured mixing differ from any fixed mixing and from no mixing).
Exploratory (uncorrected): dense - ident, dense - rand, rand - ident; trainable projection parameters (dense 16 384 per block, the others 256), seconds per run, divergences."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARMS = ["dense", "wht", "rand", "ident"]
MARGIN, ALPHA = 0.02, 0.05


def load(arm, key="loss"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    na, nb = len(a), len(b); va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)); d = a.mean() - b.mean()
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    p_tost = max(stats.t.sf((d + MARGIN) / se, df), stats.t.cdf((d - MARGIN) / se, df))
    sp = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return {"diff": float(d), "ci95": [float(d - t95 * se), float(d + t95 * se)], "ci90": [float(d - t90 * se), float(d + t90 * se)], "df": float(df),
            "p_two_sided": float(2 * stats.t.sf(abs(d / se), df)), "p_tost": float(p_tost), "d": float(d / sp)}


def classify(c, p_tost):
    if p_tost < ALPHA:
        return "equivalent (TOST, margin 0.02)"
    if c["ci95"][0] > MARGIN or c["ci95"][1] < -MARGIN:
        return "difference (95% CI beyond the margin)"
    return "inconclusive"


def main():
    cells = {a: load(a) for a in ARMS}
    div = {a: int(load(a, "diverged").sum()) for a in ARMS}
    secs = {a: float(load(a, "train_seconds").mean()) for a in ARMS}
    out = {"arms": {}}
    L = ["| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        x = cells[a]; ci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        L.append(f"| {a} | {len(x)} | {x.mean():.4f} ± {x.std(ddof=1):.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {secs[a]:.0f} | {div[a]} |")
        out["arms"][a] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "ci95": [float(ci[0]), float(ci[1])], "seconds": secs[a], "diverged": div[a]}
    pc = compare(cells["wht"], cells["dense"]); pcl = classify(pc, pc["p_tost"])
    L += ["", f"**Primary:** wht - dense = {pc['diff']:+.4f} nats/char (95% CI [{pc['ci95'][0]:+.4f}, {pc['ci95'][1]:+.4f}], 90% CI [{pc['ci90'][0]:+.4f}, {pc['ci90'][1]:+.4f}], Welch df {pc['df']:.1f}, p(TOST) = {pc['p_tost']:.4g}): **{pcl}**.",
          "H1 (|wht - dense| < 0.02 nats/char, TOST): " + ("**supported**" if pcl.startswith("equivalent") else "**not supported**"), ""]
    out["primary"] = {**pc, "verdict": pcl}
    sec = [("wht", "rand"), ("wht", "ident")]
    cs = [compare(cells[a], cells[b]) for a, b in sec]
    adj = holm([c["p_tost"] for c in cs])
    L += ["Secondary (Holm over 2 on the TOST p-values; classification with the Holm-adjusted p)", "", "| Comparison | Δ (nats/char) | 95% CI | 90% CI | Cohen's d | p (TOST) | p (TOST, Holm) | result |", "|---|---|---|---|---|---|---|---|"]
    out["secondary"] = {}
    for (a, b), c, ph in zip(sec, cs, adj):
        r = classify(c, ph); out["secondary"][f"{a}_vs_{b}"] = {**c, "p_tost_holm": float(ph), "verdict": r}
        L.append(f"| {a} - {b} | {c['diff']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | [{c['ci90'][0]:+.4f}, {c['ci90'][1]:+.4f}] | {c['d']:+.2f} | {c['p_tost']:.4g} | {ph:.4g} | {r} |")
    L += ["", "Exploratory (uncorrected)", "", "| Comparison | Δ (nats/char) | 95% CI | Cohen's d | p (two-sided) |", "|---|---|---|---|---|"]
    for a, b in (("dense", "ident"), ("dense", "rand"), ("rand", "ident")):
        c = compare(cells[a], cells[b])
        L.append(f"| {a} - {b} | {c['diff']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['d']:+.2f} | {c['p_two_sided']:.4g} |")
    L += ["", "Trainable parameters of the attention output projections of the 4 blocks: dense 65 536, wht / rand / ident 1 024 (scale and shift per channel)."]
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
