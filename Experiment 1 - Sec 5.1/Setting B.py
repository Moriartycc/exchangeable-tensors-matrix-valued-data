# Reproduces the (0.2N, 0.4N, N) tensor sub-sampling experiment with shaded 25–75% bands.

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams["text.usetex"] = True

def run_experiment(
    Ns=np.arange(10, 501, 10),
    num_trials=100,
    p=0.4,
    p1 = 0.876,
    p2 = 0.779,
    p3 = 0.586,
    rng_seed=42,
):
    rng = np.random.default_rng()
    eps = 1e-15  # avoid zero on log-scale

    stats = {pid: {"mean": [], "q25": [], "q75": []} for pid in (1, 2, 3, 4, 5)}

    for N in Ns:
        total_I = max(1, int(0.1 * N))
        total_J = max(1, int(0.2 * N))
        total_K = max(1, int(0.5 * N))

        # Build X_{ijk} = i^2 j^2 k^2 / (N1*N2*N3)^2
        i_vals = np.arange(1, total_I + 1)[:, None, None]
        j_vals = np.arange(1, total_J + 1)[None, :, None]
        k_vals = np.arange(1, total_K + 1)[None, None, :]
        denom = (total_I * total_J * total_K) ** 2
        X = (i_vals**2 * j_vals**2 * k_vals**2) / denom
        total_count = total_I * total_J * total_K

        # True mean analytically
        sum_i2 = total_I * (total_I + 1) * (2 * total_I + 1) / 6
        sum_j2 = total_J * (total_J + 1) * (2 * total_J + 1) / 6
        sum_k2 = total_K * (total_K + 1) * (2 * total_K + 1) / 6
        mu_true = (sum_i2 * sum_j2 * sum_k2) / (total_I * total_J * total_K) ** 3

        errs = {pid: [] for pid in (1, 2, 3, 4, 5)}

        for _ in range(num_trials):
            # Proc 1: sample 40% of i’s
            I = rng.choice(total_I, size=max(1, int(p * total_I)), replace=False)
            mu_hat1 = X[I, :, :].sum() / (p * total_count)
            errs[1].append(abs(mu_hat1 - mu_true))

            # Proc 2: sample 40% of j’s
            J = rng.choice(total_J, size=max(1, int(p * total_J)), replace=False)
            mu_hat2 = X[:, J, :].sum() / (p * total_count)
            errs[2].append(abs(mu_hat2 - mu_true))

            # Proc 3: sample 40% of k’s
            K = rng.choice(total_K, size=max(1, int(p * total_K)), replace=False)
            mu_hat3 = X[:, :, K].sum() / (p * total_count)
            errs[3].append(abs(mu_hat3 - mu_true))

            # Proc 4: i.i.d. Bernoulli(p)
            mask = rng.uniform(size=X.shape) < p
            mu_hat4 = X[mask].sum() / (p * total_count)
            errs[4].append(abs(mu_hat4 - mu_true))

            # Proc 5: Heuristically optimal sampling
            nI = int(np.rint(p1 * total_I))
            nJ = int(np.rint(p2 * total_J))
            nK = int(np.rint(p3 * total_K))
            I = rng.choice(total_I, size=max(1, nI), replace=False)
            J = rng.choice(total_J, size=max(1, nJ), replace=False)
            K = rng.choice(total_K, size=max(1, nK), replace=False)
            mu_hat5 = X[np.ix_(I, J, K)].sum() / (nI * nJ * nK)
            errs[5].append(abs(mu_hat5 - mu_true))

        for pid in (1, 2, 3, 4, 5):
            e = np.asarray(errs[pid])
            stats[pid]["mean"].append(e.mean())
            stats[pid]["q25"].append(np.quantile(e, 0.25))
            stats[pid]["q75"].append(np.quantile(e, 0.75))

    for pid in (1, 2, 3, 4, 5):
        for key in ("mean", "q25", "q75"):
            stats[pid][key] = np.maximum(np.asarray(stats[pid][key]), eps)

    return Ns, stats


def plot_with_iqr_bands(Ns, stats, outfile_pdf="fig-3.pdf"):
    labels = {
        1: r"Cartesian: $|I|=0.4N_1$, $|J|=N_2$, $|K|=N_3$",
        2: r"Cartesian: $|I|=N_1$, $|J|=0.4N_2$, $|K|=N_3$",
        3: r"Cartesian: $|I|=N_1$, $|J|=N_2$, $|K|=0.4N_3$",
        4: r"i.i.d.\ $\mathsf{Bernoulli}(0.4)$ per entry",
        # 5: r"Cartesian: $|I|=c_1N_1$, $|J|=c_2N_2$, $|K|=c_3N_3$"
    }

    plt.figure(figsize=(8.5, 5.2))
    for pid in (1, 2, 3, 4):
        mean = stats[pid]["mean"]
        q25 = stats[pid]["q25"]
        q75 = stats[pid]["q75"]
        plt.plot(Ns, mean, linewidth=1.6, label=labels[pid])
        plt.fill_between(Ns, q25, q75, alpha=0.25)

    plt.xlabel(r"$N$")
    plt.ylabel(r"Absolute error $|\widehat{\mu}-\mu|$")
    plt.yscale("log")
    plt.title(r"$(N_1, N_2, N_3) = (0.1N, 0.2N, 0.5N)$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile_pdf, bbox_inches="tight")
    print(f"Saved: {outfile_pdf}")


if __name__ == "__main__":
    Ns, stats = run_experiment(
        Ns=np.arange(10, 501, 10),
        num_trials=1000,
        p=0.4,
        rng_seed=42,
    )
    plot_with_iqr_bands(Ns, stats, outfile_pdf="fig-2.pdf")