# experiment_violins_with_median_and_mean_curves_q1000.py
# q=1000, N=50, q' in {200,500,800,1000}, T=100
#
# Linear x-axis in q'.
# At each q', 4 violins stacked at x=q' (overlapping vertically).
# Each violin shows distribution; median is drawn explicitly.
# Mean curves overlaid with distinct line styles.
#
# Saves: fig-violins-curves-linearx.pdf

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import dst

# ----------------------------
# Settings
# ----------------------------
q = 1000
N = 50
T = 100
rho = .99
q_primes = [200, 500, 800, 1000]
out_file = "fig-violins-curves-linearx.pdf"

labels = [
    "fixed-design DST",                   # (A)
    "sub-sampled DST (w/o replacement)",  # (B)
    "sub-sampled DST (w/ replacement)",   # (C)
    "Gaussian",                           # (D)
]

colors = ["C0", "C1", "C2", "C3"]
linestyles = ["-", "--", "-.", ":"]

rng = np.random.default_rng(2026)
inv_sqrt_q = 1.0 / np.sqrt(q)

# ----------------------------
# Helpers
# ----------------------------
def dst_ortho(x, axis=None):
    return dst(x, type=1, norm="ortho", axis=axis)

def make_fixed_design_masks(q, N, qprime):
    assert (N * qprime) % q == 0
    m = (N * qprime) // q
    seq = np.tile(np.arange(q, dtype=np.int32), m)
    masks = np.zeros((N, q), dtype=np.float32)
    for k in range(N):
        masks[k, seq[k*qprime:(k+1)*qprime]] = 1.0
    return masks

def sample_with_replacement_counts(q, qprime, rng):
    p = qprime / q
    S = rng.binomial(q, p)
    if S == 0:
        return np.zeros(q, dtype=np.float32)
    return rng.multinomial(S, np.full(q, 1.0/q)).astype(np.float32)

def sample_mu_ar1(q, rho, rng):
    """
    Sample mu ~ N(0, Sigma) where Sigma_{ij} = rho^{|i-j|} / q.
    """
    idx = np.arange(q)
    Sigma = rho ** np.abs(idx[:, None] - idx[None, :])
    L = np.linalg.cholesky(Sigma)
    return (L @ rng.normal(size=q)) / np.sqrt(q)

def run_one_trial(q, N, qprime, masksA, rng):
    p = qprime / q
    scale_dst = q / (qprime * N)
    scale_gauss = 1.0 / (qprime * N)

    mu = sample_mu_ar1(q, rho, rng)
    eps = rng.normal(size=(N, q)) * inv_sqrt_q
    thetas = mu + eps
    bar = thetas.mean(axis=0)

    U = dst_ortho(thetas, axis=1)

    hatA = scale_dst * dst_ortho(masksA * U, axis=1).sum(axis=0)

    masksB = (rng.random((N, q)) < p).astype(np.float32)
    hatB = scale_dst * dst_ortho(masksB * U, axis=1).sum(axis=0)

    countsC = np.vstack([
        sample_with_replacement_counts(q, qprime, rng)
        for _ in range(N)
    ])
    hatC = scale_dst * dst_ortho(countsC * U, axis=1).sum(axis=0)

    hatD = np.zeros(q)
    for k in range(N):
        G = rng.normal(size=(qprime, q))
        w = G @ thetas[k]
        hatD += scale_gauss * (G.T @ w)

    return np.array([
        np.linalg.norm(hatA - bar),
        np.linalg.norm(hatB - bar),
        np.linalg.norm(hatC - bar),
        np.linalg.norm(hatD - bar),
    ])

# ----------------------------
# Run experiment
# ----------------------------
errs = np.zeros((len(q_primes), T, 4))

for i, qp in enumerate(q_primes):
    masksA = make_fixed_design_masks(q, N, qp)
    for t in range(T):
        errs[i, t] = run_one_trial(q, N, qp, masksA, rng)

means = errs.mean(axis=1)
medians = np.median(errs, axis=1)

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(10.5, 5.5))
violin_width = 60  # in q'-units

for j in range(4):
    data = [errs[i, :, j] for i in range(len(q_primes))]
    vp = ax.violinplot(
        data,
        positions=q_primes,
        widths=violin_width,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for body in vp["bodies"]:
        body.set_facecolor(colors[j])
        body.set_edgecolor(colors[j])
        body.set_alpha(0.22)

    # Draw medians explicitly (short horizontal ticks)
    for i, qp in enumerate(q_primes):
        ax.hlines(
            medians[i, j],
            qp - 0.18 * violin_width,
            qp + 0.18 * violin_width,
            color=colors[j],
            linewidth=2.2,
            zorder=3,
        )

# Mean curves
for j in range(4):
    ax.plot(
        q_primes,
        means[:, j],
        color=colors[j],
        linestyle=linestyles[j],
        marker="o",
        linewidth=2.5,
        label=labels[j],
        zorder=4,
    )

ax.set_xlabel(r"$q'$", fontsize=15)
ax.set_ylabel(r"$\|\hat{\theta} - \bar{\theta}\|_2$", fontsize=15)
ax.set_xticks(q_primes)
ax.grid(True, axis="y", alpha=0.3)
ax.legend(fontsize=15)

fig.tight_layout()
fig.savefig(out_file, bbox_inches="tight")
plt.close(fig)

print("Saved:", out_file)
print("Means (rows=q', cols=A,B,C,D):\n", means)
