r"""Newton steps to the maximum of the marginal likelihood of the 30-factor fit (DESIGN.md §46.7).

python newton.py RESPONSES.txt START.npy OUT.npz SEED [DRAWS] [STEPS] [FRACTION] [PERSONS]

``RESPONSES.txt`` is the authors' file (not committed) and ``START.npy`` the free parameters in
the order of ``../somala_stopping/record.py``: slope and intercept of each item, then the
correlations by rows of the upper triangle. The traits of every person are drawn by an
independence sampler whose proposal is a multivariate t at the Laplace approximation of the
posterior, so the draws are nearly independent and nothing is shared with SOMALA. By Fisher's
identity the mean of the complete-data score of a person over the draws is the person's
marginal score. The information is the sum of their outer products (Berndt et al., 1974), which
includes the Monte Carlo noise of the means; it only scales the step, and the maximum is where
the total score is zero, whatever the scaling. The data do not follow the model exactly, so
the outer products are not the curvature and full steps end up swinging about the maximum; a
FRACTION of 0.5 then damps them. Runs with other seeds and starts give the error of the
estimate. OUT.npz holds, for each step, the parameters before it, the score, the full step and
the standard errors from the inverse of the information.
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

D, J, SIZE, DF, BURN = 30, 300, 500, 100.0, 20
FACTOR = np.array([(c // 60) * 6 + c % 6 for c in range(J)])
ORDER = np.argsort(FACTOR, kind="stable")  # the items factor by factor, ten each
ROW, COL = np.triu_indices(D, 1)
SLOPE, INTERCEPT, COR = np.arange(J) * 2, np.arange(J) * 2 + 1, 2 * J + np.arange(ROW.size)


def unpack(eta):  # type: ignore[no-untyped-def]
    """Return slopes and intercepts ``(factors, 10)`` and the inverse correlation matrix."""
    sigma = jnp.eye(D).at[ROW, COL].set(eta[COR]).at[COL, ROW].set(eta[COR])
    a, d = eta[SLOPE][ORDER].reshape(D, -1), eta[INTERCEPT][ORDER].reshape(D, -1)
    return a, d, jnp.linalg.inv(sigma)


def logpost(theta, y, par):  # type: ignore[no-untyped-def]
    """Return the log-posterior of ``(..., D)`` traits of one person up to a constant."""
    a, d, prec = par
    z = a * theta[..., None] + d
    return jnp.sum(y * z - jnp.logaddexp(0.0, z), axis=(-2, -1)) - 0.5 * jnp.sum(
        (theta @ prec) * theta, axis=-1
    )


def draw(y, key, par, n_draws):  # type: ignore[no-untyped-def]
    """Draw the traits of one person (``y``: factors by items); return them and the acceptance."""
    a, d, prec = par

    def newton(theta, _):  # type: ignore[no-untyped-def]
        p = jax.nn.sigmoid(a * theta[:, None] + d)
        grad = jnp.sum(a * (y - p), axis=1) - prec @ theta
        info = prec + jnp.diag(jnp.sum(a**2 * p * (1 - p), axis=1))
        step = jnp.linalg.solve(info, grad)
        return theta + step * jnp.minimum(1.0, 2.0 / jnp.linalg.norm(step)), info

    mode, info = jax.lax.scan(newton, jnp.zeros(D), None, length=15)
    chol = jnp.linalg.cholesky(info[-1])
    k1, k2, k3 = jax.random.split(key, 3)
    total = n_draws + BURN
    z = jax.random.normal(k1, (total, D))
    t = z / jnp.sqrt(jax.random.chisquare(k2, DF, (total,)) / DF)[:, None]
    proposal = mode + jax.scipy.linalg.solve_triangular(chol.T, t.T, lower=False).T
    logq = -0.5 * (DF + D) * jnp.log1p(jnp.sum(t**2, axis=1) / DF)
    weight = logpost(proposal, y, par) - logq
    log_u = jnp.log(jax.random.uniform(k3, (total,)))

    def move(state, inputs):  # type: ignore[no-untyped-def]
        i, u = inputs
        accept = u < weight[i] - weight[state]
        new = jnp.where(accept, i, state)
        return new, (new, accept)

    _, (index, accept) = jax.lax.scan(move, 0, (jnp.arange(total), log_u))
    return proposal[index[BURN:]], accept.mean()


def score(theta, y, par):  # type: ignore[no-untyped-def]
    """Return the mean over the draws of the complete-data score of one person, ``(n_free,)``."""
    a, d, prec = par
    residual = y - jax.nn.sigmoid(a * theta[..., None] + d)
    t = theta @ prec
    second = t.T @ t / theta.shape[0] - prec
    out = jnp.zeros(2 * J + ROW.size)
    out = out.at[SLOPE[ORDER]].set((residual * theta[..., None]).mean(axis=0).ravel())
    out = out.at[INTERCEPT[ORDER]].set(residual.mean(axis=0).ravel())
    return out.at[COR].set(second[ROW, COL])


def main() -> None:
    """Take the steps and save them."""
    jax.config.update("jax_enable_x64", True)
    seed = int(sys.argv[4])
    n_draws = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    n_steps = int(sys.argv[6]) if len(sys.argv) > 6 else 5
    fraction = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
    n = int(sys.argv[8]) if len(sys.argv) > 8 else 30_000
    y = np.loadtxt(sys.argv[1], dtype=np.int8, max_rows=30_000)[:: 30_000 // n].astype(float)
    y = y[:, ORDER].reshape(n, D, -1)
    eta = np.load(sys.argv[2])

    @jax.jit
    def batch(responses, keys, x):  # type: ignore[no-untyped-def]
        par = unpack(x)

        def one(v, key):  # type: ignore[no-untyped-def]
            theta, rate = draw(v, key, par, n_draws)
            return score(theta, v, par), rate

        s, rate = jax.vmap(one)(responses, keys)
        return s.sum(axis=0), s.T @ s, rate

    keep: dict[str, list[np.ndarray]] = {k: [] for k in ("eta", "score", "step", "se")}
    watch = COR[(ROW == 8) & (COL == 19)][0]
    for it in range(n_steps):
        start = time.time()
        total, info, rates = np.zeros(eta.size), np.zeros((eta.size, eta.size)), []
        for b in range(0, n, SIZE):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.key(seed), it), b)
            s, outer, rate = batch(y[b : b + SIZE], jax.random.split(key, SIZE), eta)
            total, info = total + np.asarray(s), info + np.asarray(outer)
            rates.append(np.asarray(rate))
        cov = np.linalg.inv(info)
        step, se = cov @ total, np.sqrt(np.diag(cov))
        for k, v in zip(keep, (eta, total, step, se), strict=True):
            keep[k].append(v)
        rate = np.concatenate(rates)
        print(
            f"step {it}: accept {rate.mean():.2f} (min {rate.min():.2f}), "
            f"step/SE RMS {np.sqrt(np.mean((step / se) ** 2)):.3f} max {abs(step / se).max():.2f}; "
            f"cor 8-19 {eta[watch]:.4f} step {step[watch]:+.4f}, SE {se[watch]:.4f}, "
            f"{time.time() - start:.0f} s",
            flush=True,
        )
        eta = eta + fraction * step
        np.savez_compressed(sys.argv[3], **{k: np.stack(v) for k, v in keep.items()})


if __name__ == "__main__":
    main()
