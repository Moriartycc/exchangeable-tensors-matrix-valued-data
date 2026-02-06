# Reproduces the 5x10xN tensor sub-sampling experiment with shaded 25–75% bands.

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams["text.usetex"] = True

def run_experiment(
    Ns=np.arange(10, 501, 10),
    num_trials=100,
    p=0.4,
    rng_seed=42,
):
    rng = np.random.default_rng()
    eps = 1e-15  # avoid zero on log-scale
    total_I, total_J = 5, 10

    # Containers: for each proc we store vectors over N of mean, q25, q75
    stats = {
        1: {"mean": [], "q25": [], "q75": []},
        2: {"mean": [], "q25": [], "q75": []},
        3: {"mean": [], "q25": [], "q75": []},
        4: {"mean": [], "q25": [], "q75": []},
    }

    for N in Ns:
        # Build X_{ijk} = i^2 j^2 k^2 / (5*10*N)^2 for i=1..5, j=1..10, k=1..N
        i_vals = np.arange(1, total_I + 1)[:, None, None]
        j_vals = np.arange(1, total_J + 1)[None, :, None]
        k_vals = np.arange(1, N + 1)[None, None, :]
        denom = (total_I * total_J * N) ** 2
        X = (i_vals**2 * j_vals**2 * k_vals**2) / denom

        total_count = total_I * total_J * N

        # True mean analytically:
        # sum_{i=1}^5 i^2 = 55; sum_{j=1}^{10} j^2 = 385; sum_{k=1}^N k^2 = N(N+1)(2N+1)/6
        sum_i2 = 55
        sum_j2 = 385
        sum_k2 = N * (N + 1) * (2 * N + 1) // 6
        mu_true = (sum_i2 * sum_j2 * sum_k2) / (total_I * total_J * N) ** 3

        # Collect per-trial absolute errors for each procedure
        errs = {1: [], 2: [], 3: [], 4: []}

        for _ in range(num_trials):
            # Proc 1: |I|=2, |J|=10, |K|=N  (take 2 of 5 rows)
            I = rng.choice(total_I, size=2, replace=False)
            mu_hat1 = X[I, :, :].sum() / (p * total_count)
            errs[1].append(abs(mu_hat1 - mu_true))

            # Proc 2: |I|=5, |J|=4, |K|=N  (take 4 of 10 columns)
            J = rng.choice(total_J, size=4, replace=False)
            mu_hat2 = X[:, J, :].sum() / (p * total_count)
            errs[2].append(abs(mu_hat2 - mu_true))

            # Proc 3: |I|=5, |J|=10, |K|=0.4N  (take 40% of k's)
            K = rng.choice(N, size=int(p * N), replace=False)
            mu_hat3 = X[:, :, K].sum() / (p * total_count)
            errs[3].append(abs(mu_hat3 - mu_true))

            # Proc 4: i.i.d. Bernoulli(p) over all entries
            mask = rng.uniform(size=X.shape) < p
            mu_hat4 = X[mask].sum() / (p * total_count)
            errs[4].append(abs(mu_hat4 - mu_true))

        # Summarize: mean, 25th, 75th percentiles for each procedure at this N
        for pid in (1, 2, 3, 4):
            e = np.asarray(errs[pid])
            stats[pid]["mean"].append(e.mean())
            stats[pid]["q25"].append(np.quantile(e, 0.25))
            stats[pid]["q75"].append(np.quantile(e, 0.75))

    # Convert lists to arrays and floor at eps for log plotting
    for pid in (1, 2, 3, 4):
        for key in ("mean", "q25", "q75"):
            stats[pid][key] = np.maximum(np.asarray(stats[pid][key]), eps)

    return Ns, stats


def plot_with_iqr_bands(Ns, stats, outfile_pdf="fig-1.pdf"):
    labels = {
        1: r"Cartesian: $|I|=0.4N_1$, $|J|=N_2$, $|K|=N_3$",
        2: r"Cartesian: $|I|=N_1$, $|J|=0.4N_2$, $|K|=N_3$",
        3: r"Cartesian: $|I|=N_1$, $|J|=N_2$, $|K|=0.4N_3$",
        4: r"i.i.d.\ $\mathsf{Bernoulli}(0.4)$ per entry",
    }

    plt.figure(figsize=(8.5, 5.2))
    for pid in (1, 2, 3, 4):
        mean = stats[pid]["mean"]
        q25 = stats[pid]["q25"]
        q75 = stats[pid]["q75"]

        plt.plot(Ns, mean, linewidth=1.6, label=labels[pid])
        plt.fill_between(Ns, q25, q75, alpha=0.25)

    plt.xlabel(r"$N$")
    plt.ylabel(r"Absolute error $|\widehat{\mu} − \mu|$")
    plt.yscale("log")
    plt.title(r"$(N_1, N_2, N_3) = (5, 10, N)$")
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
    plot_with_iqr_bands(Ns, stats, outfile_pdf="fig-1.pdf")
