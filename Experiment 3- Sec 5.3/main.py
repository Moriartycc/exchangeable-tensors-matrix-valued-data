from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Callable, List

import numpy as np
import matplotlib.pyplot as plt


# -------------------------
# Linear algebra utilities
# -------------------------

def cg_solve(
    matvec: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    x0: np.ndarray | None = None,
    tol: float = 1e-10,
    maxiter: int = 500,
) -> np.ndarray:
    b = b.astype(np.float64, copy=False)
    x = np.zeros_like(b) if x0 is None else x0.astype(np.float64, copy=True)

    r = b - matvec(x)
    b_norm = np.linalg.norm(b)
    if b_norm == 0:
        return x

    r_norm = np.linalg.norm(r)
    if r_norm / b_norm <= tol:
        return x

    p = r.copy()
    rs_old = float(r @ r)

    for _ in range(maxiter):
        Ap = matvec(p)
        denom = float(p @ Ap)
        if denom <= 0:
            break

        alpha = rs_old / denom
        x += alpha * p
        r -= alpha * Ap

        rs_new = float(r @ r)
        if math.sqrt(rs_new) / b_norm <= tol:
            break

        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return x


# -------------------------
# Data + local solver
# -------------------------

@dataclass
class Client:
    X: np.ndarray          # (n, q)
    y: np.ndarray          # (n,)
    b: np.ndarray          # X^T y (q,)
    chol_L: np.ndarray     # Cholesky of M = I + (1/lam) X X^T  (n,n)
    lam: float

    def apply_Ainv(self, u: np.ndarray) -> np.ndarray:
        lam = self.lam
        X = self.X

        tmp = X @ u
        z = np.linalg.solve(self.chol_L, tmp)
        w = np.linalg.solve(self.chol_L.T, z)

        return (1.0 / lam) * u - (1.0 / (lam * lam)) * (X.T @ w)

    def theta_from_global(self, bar_theta: np.ndarray) -> np.ndarray:
        return self.apply_Ainv(self.b + self.lam * bar_theta)


def make_clients(
    q: int,
    N: int,
    n: int,
    sigma2: float,
    lam: float,
    seed: int,
) -> List[Client]:
    rng = np.random.default_rng(seed)
    theta_star = np.zeros(q, dtype=np.float64)
    theta_star[0] = 1.0  # e1

    clients: List[Client] = []
    for _ in range(N):
        X = rng.normal(loc=0.0, scale=1.0 / math.sqrt(q), size=(n, q)).astype(np.float64)
        eps = rng.normal(loc=0.0, scale=math.sqrt(sigma2), size=n).astype(np.float64)
        y = X @ theta_star + eps

        b = X.T @ y

        XXt = X @ X.T
        M = np.eye(n, dtype=np.float64) + (1.0 / lam) * XXt
        chol_L = np.linalg.cholesky(M)

        clients.append(Client(X=X, y=y, b=b, chol_L=chol_L, lam=lam))

    return clients


# -------------------------
# Sketch matrices
# -------------------------

def dst_orthogonal_matrix(q: int) -> np.ndarray:
    i = np.arange(1, q + 1, dtype=np.float64).reshape(-1, 1)
    j = np.arange(1, q + 1, dtype=np.float64).reshape(1, -1)
    U = math.sqrt(2.0 / (q + 1.0)) * np.sin(np.pi * i * j / (q + 1.0))
    return U


def make_dst_U_list(q: int, q_prime: int, N: int) -> List[np.ndarray]:
    if (q_prime * N) % q != 0:
        print(
            f"WARNING: q' * N = {q_prime*N} is not a multiple of q = {q}. "
            "Then sum_k U_k^T U_k will not be exactly I_q (the paper assumes it is)."
        )

    U = dst_orthogonal_matrix(q)
    scale = math.sqrt(q / (q_prime * N))

    U_list: List[np.ndarray] = []
    for k in range(N):
        idx = (np.arange(k * q_prime, (k + 1) * q_prime) % q).astype(int)
        U_k = scale * (U[:, idx].T)  # (q', q)
        U_list.append(U_k.astype(np.float64, copy=False))

    return U_list


def gaussian_U_list(q: int, q_prime: int, N: int, rng: np.random.Generator) -> List[np.ndarray]:
    scale = 1.0 / math.sqrt(q_prime * N)
    mats = rng.normal(loc=0.0, scale=scale, size=(N, q_prime, q)).astype(np.float64)
    return [mats[k] for k in range(N)]


# -------------------------
# Reference fixed point (no comm constraint)
# -------------------------

def compute_bar_theta_star(
    clients: List[Client],
    q: int,
    lam: float,
    cg_tol: float = 1e-10,
    cg_maxiter: int = 300,
) -> np.ndarray:
    N = len(clients)

    b_star = np.zeros(q, dtype=np.float64)
    for c in clients:
        b_star += c.apply_Ainv(c.b)

    def Astar_matvec(v: np.ndarray) -> np.ndarray:
        out = N * v.astype(np.float64, copy=False)
        tmp_sum = np.zeros(q, dtype=np.float64)
        for c in clients:
            tmp_sum += c.apply_Ainv(v)
        out -= lam * tmp_sum
        return out

    x = cg_solve(Astar_matvec, b_star, tol=cg_tol, maxiter=cg_maxiter)
    return x


# -------------------------
# Main experiment loop
# -------------------------

def run_sketching_rtfa(
    clients: List[Client],
    U_scheme: str,
    q: int,
    q_prime: int,
    N: int,
    T: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 12345)

    U_dst_list = None
    if U_scheme.lower() == "dst":
        U_dst_list = make_dst_U_list(q=q, q_prime=q_prime, N=N)

    lam = clients[0].lam
    bar_theta_star = compute_bar_theta_star(clients, q=q, lam=lam)

    bar_theta = np.zeros(q, dtype=np.float64)
    errs = np.zeros(T + 1, dtype=np.float64)
    errs[0] = np.linalg.norm(bar_theta - bar_theta_star)

    for t in range(1, T + 1):
        pi = rng.permutation(N)

        if U_scheme.lower() == "gaussian":
            U_list = gaussian_U_list(q=q, q_prime=q_prime, N=N, rng=rng)
        elif U_scheme.lower() == "dst":
            U_list = U_dst_list
        else:
            raise ValueError("U_scheme must be 'dst' or 'gaussian'.")

        bar_new = np.zeros(q, dtype=np.float64)

        for k in range(N):
            theta_k = clients[k].theta_from_global(bar_theta)

            U_assigned = U_list[pi[k]]
            phi_k = U_assigned @ theta_k
            bar_new += U_assigned.T @ phi_k

        bar_theta = bar_new
        errs[t] = np.linalg.norm(bar_theta - bar_theta_star)

    return errs


def summarize_trials(errs_trials: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    errs_trials: (num_trials, T+1)
    returns: mean, q25, q75 over trials, each shape (T+1,)
    """
    mean = errs_trials.mean(axis=0)
    q25 = np.quantile(errs_trials, 0.25, axis=0)
    q75 = np.quantile(errs_trials, 0.75, axis=0)
    return mean, q25, q75


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q_prime", type=int, default=200, help="Sketch dimension q' (default 200)")
    parser.add_argument("--sigma2", type=float, default=0.2, help="Noise variance sigma^2 (default 0.2)")
    parser.add_argument("--lam", type=float, default=0.5, help="Regularization lambda (default 0.5)")
    parser.add_argument("--n", type=int, default=200, help="Local sample size n per client (default 200)")
    parser.add_argument("--T", type=int, default=100, help="Number of rounds (default 100)")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed (default 0)")
    parser.add_argument("--num_trials", type=int, default=100, help="Number of trials (default 100)")
    parser.add_argument("--save", type=str, default="", help="Optional path to save the figure (e.g. fig.png)")
    args = parser.parse_args()

    q = 1000
    N = 50
    T = args.T

    # Use a SeedSequence so trials are distinct and reproducible.
    ss = np.random.SeedSequence(args.seed)
    trial_seeds = ss.spawn(args.num_trials)

    err_dst_trials = np.zeros((args.num_trials, T + 1), dtype=np.float64)
    err_gauss_trials = np.zeros((args.num_trials, T + 1), dtype=np.float64)

    for i in range(args.num_trials):
        trial_seed = int(trial_seeds[i].generate_state(1)[0])

        # New dataset per trial; within a trial, use the same clients for both schemes.
        clients = make_clients(
            q=q, N=N, n=args.n, sigma2=args.sigma2, lam=args.lam, seed=trial_seed
        )

        err_dst_trials[i] = run_sketching_rtfa(
            clients=clients,
            U_scheme="dst",
            q=q,
            q_prime=args.q_prime,
            N=N,
            T=T,
            seed=trial_seed + 17,
        )

        err_gauss_trials[i] = run_sketching_rtfa(
            clients=clients,
            U_scheme="gaussian",
            q=q,
            q_prime=args.q_prime,
            N=N,
            T=T,
            seed=trial_seed + 999,
        )

        if (i + 1) % 10 == 0:
            print(f"Completed {i+1}/{args.num_trials} trials")

    mean_dst, q25_dst, q75_dst = summarize_trials(err_dst_trials)
    mean_ga, q25_ga, q75_ga = summarize_trials(err_gauss_trials)

    x = np.arange(T + 1)

    plt.figure(figsize=(8, 5))

    # Shaded 25%-75% bands (no legend entries)
    plt.fill_between(x, q25_dst, q75_dst, alpha=0.2, label="_nolegend_")
    plt.fill_between(x, q25_ga, q75_ga, alpha=0.2, label="_nolegend_")

    # Average curves (keep your labels/legend/title style unchanged)
    plt.semilogy(mean_dst, label="Fixed design DST sketching")
    plt.semilogy(mean_ga, label="Random Gaussian sketching (baseline)")

    plt.xlabel("Iteration t", fontsize=15)
    plt.ylabel(r"$\|\bar{\theta}_t - \bar{\theta}^*\|_2$", fontsize=15)
    plt.title(rf"$q=1000,\ N=50,\ q'={args.q_prime},\ \sigma^2={args.sigma2},\ \lambda={args.lam},\ n={args.n}$", fontsize=15)
    plt.grid(True, which="both", linestyle="--", linewidth=0.7)
    plt.legend(fontsize=15)
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=200)
        print(f"Saved figure to: {args.save}")

    plt.show()


if __name__ == "__main__":
    main()
