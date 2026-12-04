r"""Rotation and alignment of exploratory Gibbs draws (experimental; DESIGN.md §43.17).

The exploratory model samples unconstrained slopes with a rotation-invariant prior, so each draw
:math:`\mathbf A_s` is known only up to an orthogonal :math:`\mathbf R`. Per draw, the
standardized loadings :math:`\boldsymbol\Lambda_s` are

1. turned toward the principal axes :math:`\mathbf L_0` of
   :math:`\bar{\mathbf M}=S^{-1}\sum_s\boldsymbol\Lambda_s\boldsymbol\Lambda_s^\top` by the
   orthogonal Procrustes rotation (Schönemann, 1966);
2. rotated by :func:`flexpyirt.rotate` (the criterion of ``FitResult.loadings()``, §41.6);
3. matched to a reference by a signed column permutation, by linear assignment (Kuhn, 1955),
   with the reference updated to the mean of the aligned draws until no draw changes (the
   sign-and-permutation step of Papastamoulis & Ntzoufras, 2022).

The functions here are NumPy/SciPy and run outside jit.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from flexpyirt.errors import ConvergenceWarning
from flexpyirt.rotation import rotate

__all__ = [
    "AlignedDraws",
    "align_signed_permutations",
    "principal_reference",
    "procrustes_rotations",
    "rotate_and_align",
    "standardized_loadings",
]

# Logistic-to-normal-ogive constant of the standardized loadings (as mirt and §41.6).
LOGISTIC_SCALE = 1.702
MAX_ALIGNMENT_PASSES = 20


class AlignedDraws(NamedTuple):
    r"""Rotated and aligned draws, each with leading (chains, draws) axes.

    ``loadings`` :math:`\boldsymbol\Lambda_s^*` (…, J, K), ``slopes`` :math:`\mathbf A_s\mathbf G_s`
    (…, J, K), ``phi`` :math:`\boldsymbol\Phi_s` (…, K, K), ``communality`` :math:`h_{js}^2`
    (…, J), ``person_transform`` :math:`\mathbf H_s` (…, K, K) with rotated persons
    :math:`\boldsymbol\theta_{is}^{*\top}=\boldsymbol\theta_{is}^\top\mathbf H_s`, and
    ``n_unconverged``, the number of draws whose rotation did not converge, and ``oblique``,
    whether the rotation is oblique.
    """

    loadings: NDArray[np.float64]
    slopes: NDArray[np.float64]
    phi: NDArray[np.float64]
    communality: NDArray[np.float64]
    person_transform: NDArray[np.float64]
    n_unconverged: int
    oblique: bool


def standardized_loadings(slopes: NDArray[np.float64], *, scale: float) -> NDArray[np.float64]:
    r"""Return :math:`\boldsymbol\lambda_j=(\mathbf a_j/c)/\sqrt{1+\lVert\mathbf a_j/c\rVert^2}`.

    ``slopes`` has the factor axis last; ``scale`` is :math:`c` (1.702 for the logit as mirt's
    ``summary()``, 1 for the probit; Bock, Gibbons & Muraki, 1988).
    """
    scaled = np.asarray(slopes, dtype=np.float64) / scale
    out: NDArray[np.float64] = scaled / np.sqrt(1.0 + np.sum(scaled**2, axis=-1, keepdims=True))
    return out


def principal_reference(loadings: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Return the principal axes :math:`\mathbf L_0=\mathbf V_K\mathbf E_K^{1/2}` of the draws.

    ``loadings`` has shape (S, J, K); :math:`\mathbf V_K`, :math:`\mathbf E_K` are the leading
    eigenvectors and eigenvalues of the invariant
    :math:`\bar{\mathbf M}=S^{-1}\sum_s\boldsymbol\Lambda_s\boldsymbol\Lambda_s^\top`. Each column
    is reflected to have a positive sum.
    """
    n_factors = loadings.shape[-1]
    mean_cross = np.einsum("sjk,slk->jl", loadings, loadings) / loadings.shape[0]
    values, vectors = np.linalg.eigh(mean_cross)
    order = np.argsort(values)[::-1][:n_factors]
    reference = vectors[:, order] * np.sqrt(np.maximum(values[order], 0.0))
    sign = np.where(reference.sum(axis=0) < 0.0, -1.0, 1.0)
    out: NDArray[np.float64] = reference * sign
    return out


def procrustes_rotations(
    loadings: NDArray[np.float64], reference: NDArray[np.float64]
) -> NDArray[np.float64]:
    r"""Return the orthogonal Procrustes rotations of the draws toward a reference.

    :math:`\mathbf R_s` minimizes :math:`\lVert\boldsymbol\Lambda_s\mathbf R_s-\mathbf L_0
    \rVert_F`, :math:`\mathbf R_s=\mathbf U\mathbf V^\top` from the SVD
    :math:`\boldsymbol\Lambda_s^\top\mathbf L_0=\mathbf U\mathbf D\mathbf V^\top` (Schönemann,
    1966); ``loadings`` (S, J, K), result (S, K, K).
    """
    cross = np.einsum("sjk,jl->skl", loadings, reference)
    u, _, vt = np.linalg.svd(cross)
    out: NDArray[np.float64] = u @ vt
    return out


def align_signed_permutations(
    loadings: NDArray[np.float64], reference: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    r"""Match each draw's columns to a reference by a signed permutation.

    For draw :math:`s` the permutation :math:`\mathbf P_s` and signs :math:`\mathbf S_s` maximize
    :math:`\operatorname{tr}(\mathbf S_s\mathbf P_s^\top\boldsymbol\Lambda_s^\top
    \boldsymbol\Lambda_{\text{ref}})`: a linear assignment on the absolute cross-products (Kuhn,
    1955) and the signs of the matched entries. The reference is then the mean of the aligned
    draws, repeated until no draw changes (at most 20 passes; Papastamoulis & Ntzoufras, 2022).

    Parameters
    ----------
    loadings : numpy.ndarray, shape (S, J, K)
        Rotated loadings of each draw.
    reference : numpy.ndarray, shape (J, K)
        Starting reference.

    Returns
    -------
    permutation : numpy.ndarray of int, shape (S, K)
        Aligned column ``m`` of draw ``s`` is its column ``permutation[s, m]``.
    sign : numpy.ndarray, shape (S, K)
        Signs applied after the permutation.
    reference : numpy.ndarray, shape (J, K)
        Final reference (mean of the aligned draws).
    """
    n_draws, _, n_factors = loadings.shape
    permutation = np.tile(np.arange(n_factors), (n_draws, 1))
    sign = np.ones((n_draws, n_factors))
    for _ in range(MAX_ALIGNMENT_PASSES):
        cross = np.einsum("sji,jm->sim", loadings, reference)
        new_perm = np.empty_like(permutation)
        new_sign = np.empty_like(sign)
        for s in range(n_draws):
            rows, cols = linear_sum_assignment(-np.abs(cross[s]))
            new_perm[s, cols] = rows
            matched = cross[s, rows, cols]
            new_sign[s, cols] = np.where(matched < 0.0, -1.0, 1.0)
        changed = not (np.array_equal(new_perm, permutation) and np.array_equal(new_sign, sign))
        permutation, sign = new_perm, new_sign
        aligned = np.take_along_axis(loadings, permutation[:, None, :], axis=2) * sign[:, None, :]
        reference = aligned.mean(axis=0)
        if not changed:
            break
    return permutation, sign, reference


def _signed_permutation_matrices(
    permutation: NDArray[np.int64], sign: NDArray[np.float64]
) -> NDArray[np.float64]:
    r"""Return :math:`\mathbf P_s\mathbf S_s` (S, K, K).

    Column ``m`` is ``sign[s, m]`` times the unit vector of row ``permutation[s, m]``.
    """
    n_draws, n_factors = permutation.shape
    out = np.zeros((n_draws, n_factors, n_factors))
    rows = np.arange(n_draws)[:, None]
    out[rows, permutation, np.arange(n_factors)[None, :]] = sign
    return out


class _Rotated(NamedTuple):
    loadings: NDArray[np.float64]
    phi: NDArray[np.float64]
    to_persons: NDArray[np.float64]
    to_slopes: NDArray[np.float64]
    n_unconverged: int


def _rotate_one_by_one(
    turned: NDArray[np.float64], rotation: str, options: dict[str, Any]
) -> _Rotated:
    """Rotate each draw with :func:`flexpyirt.rotate` (the code of ``FitResult.loadings()``)."""
    loadings = np.empty_like(turned)
    n_draws, _, n_factors = turned.shape
    phi = np.empty((n_draws, n_factors, n_factors))
    to_persons = np.empty_like(phi)
    to_slopes = np.empty_like(phi)
    n_unconverged = 0
    for s in range(n_draws):
        result = rotate(turned[s], method=rotation, **options)  # type: ignore[arg-type]
        t = result.rotation_matrix
        n_unconverged += int(not result.converged)
        loadings[s] = result.loadings.to_numpy()
        phi[s] = result.phi.to_numpy()
        to_persons[s] = t
        to_slopes[s] = np.linalg.inv(t).T if result.oblique else t
    return _Rotated(loadings, phi, to_persons, to_slopes, n_unconverged)


def rotate_and_align(
    slopes: NDArray[np.float64],
    *,
    scale: float,
    rotation: str,
    rotation_options: Mapping[str, Any] | None = None,
) -> AlignedDraws:
    r"""Rotate and align exploratory slope draws (DESIGN.md §43.17).

    Parameters
    ----------
    slopes : numpy.ndarray, shape (chains, draws, J, K)
        Unconstrained slope draws in the sampling orientation.
    scale : float
        :math:`c` of :func:`standardized_loadings`.
    rotation : str
        A method of :func:`flexpyirt.rotate`, or ``"none"`` (Procrustes to the principal axes and
        the signed-permutation alignment only).
    rotation_options : mapping, optional
        Keyword arguments of :func:`flexpyirt.rotate`.

    Returns
    -------
    AlignedDraws
        With :math:`\mathbf G_s=\mathbf R_s\mathbf T_s^{-\top}\mathbf P_s\mathbf S_s` (oblique;
        :math:`\mathbf T_s` orthogonal), slopes :math:`\mathbf A_s\mathbf G_s` and
        :math:`\mathbf H_s=\mathbf R_s\mathbf T_s\mathbf P_s\mathbf S_s`.
    """
    options = dict(rotation_options or {})
    n_chains, n_draws, n_items, n_factors = slopes.shape
    flat_slopes = slopes.reshape(-1, n_items, n_factors)
    lam = standardized_loadings(flat_slopes, scale=scale)
    reference0 = principal_reference(lam)
    procrustes = procrustes_rotations(lam, reference0)
    turned = lam @ procrustes
    n_total = turned.shape[0]
    to_slopes = np.tile(np.eye(n_factors), (n_total, 1, 1))
    to_persons = np.tile(np.eye(n_factors), (n_total, 1, 1))
    phi = np.tile(np.eye(n_factors), (n_total, 1, 1))
    rotated = turned.copy()
    n_unconverged = 0
    oblique = False
    first_reference = reference0
    if rotation != "none":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            first = rotate(reference0, method=rotation, **options)  # type: ignore[arg-type]
            first_reference, oblique = first.loadings.to_numpy(), first.oblique
            done = _rotate_one_by_one(turned, rotation, options)
        rotated, phi, to_persons, to_slopes = (
            done.loadings,
            done.phi,
            done.to_persons,
            done.to_slopes,
        )
        n_unconverged = done.n_unconverged
    permutation, sign, _ = align_signed_permutations(rotated, first_reference)
    signed = _signed_permutation_matrices(permutation, sign)
    g = procrustes @ to_slopes @ signed
    h = procrustes @ to_persons @ signed
    aligned = rotated @ signed
    phi = np.swapaxes(signed, -1, -2) @ phi @ signed
    communality = np.sum(lam**2, axis=-1)
    lead = (n_chains, n_draws)
    return AlignedDraws(
        loadings=aligned.reshape(*lead, n_items, n_factors),
        slopes=(flat_slopes @ g).reshape(*lead, n_items, n_factors),
        phi=phi.reshape(*lead, n_factors, n_factors),
        communality=communality.reshape(*lead, n_items),
        person_transform=h.reshape(*lead, n_factors, n_factors),
        n_unconverged=n_unconverged,
        oblique=oblique,
    )
