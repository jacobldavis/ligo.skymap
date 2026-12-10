#
# Copyright (C) 2025 Jacob Davis
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#

from functools import partial

import jax.numpy as jnp
from jax import jit, lax, vmap

from ligo.skymap.jaxcore.integrate import integrator_eval, integrator_init
from ligo.skymap.jaxcore.moc import (
    default_log_radial_integrator_size,
    nest2uniq64,
    ntwopsi,
    uniq2order64,
    uniq2pixarea64,
)
from ligo.skymap.jaxcore.pixel import (
    bsm_pixel_accum_jax,
    bsm_pixel_dist_jax,
    bsm_pixel_prob_jax,
)

_MAX_NIFOS = 5
_MAX_NSAMPLES = 1000
_NSAMPLES_BLOCK = 64


@jit
def logsumexp(accum, log_weight):
    """
    Compute log-sum-exp across interferometers with numerical stability.

    Parameters
    ----------
    accum : array_like
        Log-likelihood values for each interferometer.
    log_weight : float
        Logarithmic weight applied to the result.

    Returns
    -------
    float
        Final normalized log-evidence value.
    """
    max_accum = jnp.max(accum, axis=0)
    shifted = accum - max_accum
    sum_accum = jnp.sum(jnp.exp(shifted), axis=0)
    result = jnp.log(sum_accum) + max_accum + log_weight
    return result


@partial(jit, static_argnames=["last_n"])
def bayestar_pixels_refine(uniqs, pixels, last_n):
    """
    Split the last_n pixels into 4 children each, consuming unused rows.

    Parameters
    ----------
    uniqs : array_like
        Input UNIQ index array, with unused rows (UNIQ 0) at the front.
    pixels : array_like
        Input pixel array.
    last_n : int
        Number of pixels to split.

    Returns
    -------
    tuple
        Refined UNIQ index array and pixel array.
    """
    length = pixels.shape[0]
    prefix_len = length - last_n

    parent_uniqs = uniqs[prefix_len:]

    # Generate all children
    child_uniqs = (4 * parent_uniqs[:, None] + jnp.arange(4)).ravel()
    child_pixels = jnp.zeros((4 * last_n, pixels.shape[1]), dtype=pixels.dtype)

    uniqs = jnp.concatenate([uniqs[3 * last_n : prefix_len], child_uniqs])
    pixels = jnp.concatenate([pixels[3 * last_n : prefix_len], child_pixels], axis=0)

    return uniqs, pixels


@jit
def bayestar_pixels_sort_prob(uniqs, pixels):
    """
    Sort pixels in ascending order of posterior probability.

    Parameters
    ----------
    uniqs : array_like
        UNIQ index array.
    pixels : array_like
        Pixel array with the log-probability split over columns 0 and 1.

    Returns
    -------
    tuple
        Sorted UNIQ index array and pixel array.
    """

    def compute_score(uniq, pixel):
        logp = pixel[0] + pixel[1]
        order = uniq2order64(uniq)
        return jnp.where(uniq > 0, logp - 2 * jnp.log(2) * order, -jnp.inf)

    scores = vmap(compute_score)(uniqs, pixels)
    sorted_indices = jnp.argsort(scores)
    return uniqs[sorted_indices], pixels[sorted_indices]


@jit
def bayestar_pixels_sort_uniq(uniqs, pixels):
    """
    Sort pixels by HEALPix UNIQ index.

    Parameters
    ----------
    uniqs : array_like
        UNIQ index array.
    pixels : array_like
        Pixel array.

    Returns
    -------
    tuple
        Sorted UNIQ index array and pixel array.
    """
    sorted_indices = jnp.argsort(uniqs)
    return uniqs[sorted_indices], pixels[sorted_indices]


@partial(jit, static_argnames=["bs"])
def bsm_jax(
    min_distance,
    max_distance,
    prior_distance_power,
    cosmology,
    gmst,
    sample_rate,
    epochs,
    snrs,
    responses,
    locations,
    horizons,
    rescale_loglikelihood,
    ifo_mask=None,
    sample_mask=None,
    bs=96,
):
    """
    Compute Bayesian sky localization and distance posteriors.

    Parameters
    ----------
    min_distance, max_distance : float
        Bounds for source distance prior.
    prior_distance_power : float
        Power-law exponent for distance prior.
    cosmology : object
        Cosmology parameters (used in distance conversions).
    gmst : float
        Greenwich Mean Sidereal Time.
    sample_rate : float
        Sampling frequency in Hz.
    epochs : array_like
        Trigger times for each detector.
    snrs : array_like
        SNR time series.
    responses : array_like
        Detector tensor responses.
    locations : array_like
        Detector positions.
    horizons : array_like
        Horizon distances for each detector.
    rescale_loglikelihood : float
        Scaling factor for log-likelihood.
    ifo_mask : array_like, optional
        Mask indicating active detectors, if the inputs are padded.
    sample_mask : array_like, optional
        Mask indicating active SNR samples, if the inputs are padded.
    bs : int
        batch_size for lax.map operations

    Returns
    -------
    tuple
        UNIQ indices + pixel array with posterior, mean, std distance
        + log Bayes factors.
    """
    if ifo_mask is None:
        ifo_mask = jnp.ones(epochs.shape[0])
    if sample_mask is None:
        sample_mask = jnp.ones(snrs.shape[1])

    # Initialize integrators
    pmax = jnp.sqrt(0.5 * jnp.sum(jnp.square(horizons))) * rescale_loglikelihood
    integrators = [
        integrator_init(
            min_distance,
            max_distance,
            prior_distance_power + k,
            cosmology,
            pmax,
            default_log_radial_integrator_size,
        )
        for k in range(3)
    ]
    regions, limits = zip(*integrators)
    integrators_values = (regions, limits)

    # Initialize pixels
    order0 = 4
    nside = 2**order0
    npix0 = 12 * nside * nside
    nrefine = 7
    length = npix0 + nrefine * 3 * (npix0 // 4)
    uniqs = jnp.zeros(length, dtype=jnp.int32)
    uniqs = uniqs.at[-npix0:].set(nest2uniq64(order0, jnp.arange(npix0)))
    pixels = jnp.zeros((length, 4))

    # Compute the coherent probability map
    # and incoherent evidence at the lowest order
    log_norm = -jnp.log(
        2 * (2 * jnp.pi) * (4 * jnp.pi) * ntwopsi * jnp.sum(sample_mask)
    )
    log_norm -= integrator_eval(
        regions[0][0],
        regions[0][1],
        regions[0][2],
        limits[0],
        0,
        0,
        -jnp.inf,
        -jnp.inf,
    )
    accum = jnp.zeros((npix0, epochs.shape[0]))

    def update_pixel_row(uniq, px_row):
        return bsm_pixel_prob_jax(
            integrators_values,
            uniq,
            px_row,
            gmst,
            ifo_mask,
            sample_mask,
            sample_rate,
            epochs,
            snrs,
            responses,
            locations,
            horizons,
            rescale_loglikelihood,
        )

    def update_acc_row(uniq, iifo):
        return bsm_pixel_accum_jax(
            integrators_values,
            uniq,
            gmst,
            lax.dynamic_slice(ifo_mask, (iifo,), (1,)),
            sample_mask,
            sample_rate,
            lax.dynamic_slice(epochs, (iifo,), (1,)),
            lax.dynamic_slice(snrs, (iifo, 0, 0), (1, snrs.shape[1], snrs.shape[2])),
            lax.dynamic_slice(
                responses, (iifo, 0, 0), (1, responses.shape[1], responses.shape[2])
            ),
            lax.dynamic_slice(locations, (iifo, 0), (1, locations.shape[1])),
            lax.dynamic_slice(horizons, (iifo,), (1,)),
            rescale_loglikelihood,
        )

    def run_all_vmap(uniqs, pixels, accum):
        pixels_new_rows = lax.map(
            lambda row: update_pixel_row(*row),
            (uniqs[-npix0:], pixels[-npix0:]),
            batch_size=bs,
        )
        pixels = pixels.at[-npix0:].set(pixels_new_rows)

        def update_incoherent(uniq):
            return vmap(lambda i: update_acc_row(uniq, i))(jnp.arange(epochs.shape[0]))

        accum = lax.map(update_incoherent, uniqs[-npix0:], batch_size=bs)

        return pixels, accum

    pixels, accum = run_all_vmap(uniqs, pixels, accum)

    log_weight = log_norm + jnp.log(uniq2pixarea64(uniqs[-1]))
    log_evidence_incoherent = logsumexp(accum, log_weight)

    uniqs, pixels = bayestar_pixels_sort_prob(uniqs, pixels)

    # Adaptively refine until order=11
    def refine_vmap(_, state):
        uniqs, pixels = bayestar_pixels_refine(*state, npix0 // 4)

        updated_rows = lax.map(
            lambda row: update_pixel_row(*row),
            (uniqs[-npix0:], pixels[-npix0:]),
            batch_size=bs,
        )
        pixels = pixels.at[-(npix0):].set(updated_rows)

        return bayestar_pixels_sort_prob(uniqs, pixels)

    uniqs, pixels = lax.fori_loop(0, nrefine, refine_vmap, (uniqs, pixels))

    # Evaluate distance layers
    def update_distance_row(uniq, px):
        return bsm_pixel_dist_jax(
            integrators_values,
            uniq,
            px,
            gmst,
            ifo_mask,
            sample_mask,
            sample_rate,
            epochs,
            snrs,
            responses,
            locations,
            horizons,
            rescale_loglikelihood,
        )

    distance_rows = lax.map(
        lambda row: update_distance_row(*row), (uniqs, pixels), batch_size=bs
    )
    pixels = pixels.at[:].set(distance_rows)

    # --- DONE SECTION ---

    # Rescale so that log(max) = 0
    max_logp = pixels[length - 1, 0] + pixels[length - 1, 1]
    pixels = pixels.at[:, 1:].add(-pixels[length - 1, 1])
    pixels = pixels.at[:, 0].add(-pixels[length - 1, 0])

    # Determine normalization of map
    pixareas = vmap(uniq2pixarea64)(uniqs)
    dp_unnorm = jnp.exp(pixels[:, 0] + pixels[:, 1]) * pixareas
    norm = jnp.sum(jnp.where(dp_unnorm > 0, dp_unnorm, 0.0))
    log_evidence_coherent = jnp.log(norm) + max_logp + log_norm
    inv_norm = 1.0 / norm

    # Rescale, normalize, and prepare output
    def prepare_output(px):
        logp = px[0] + px[1]
        prob = jnp.exp(logp) * inv_norm
        rmean = jnp.exp(px[2] - px[1])
        rvar = jnp.exp(px[3] - px[1]) - rmean**2
        rmean = jnp.where(rvar >= 0, rmean, jnp.inf)
        rstd = jnp.where(rvar >= 0, jnp.sqrt(rvar), 1.0)
        return jnp.stack([prob, rmean, rstd])

    pixels = vmap(prepare_output)(pixels)

    # Sort pixels by ascending NUNIQ index
    uniqs, pixels = bayestar_pixels_sort_uniq(uniqs, pixels)

    # Calculate log Bayes factor and return results
    log_bci = log_bsn = log_evidence_coherent
    log_bci -= jnp.sum(jnp.where(ifo_mask > 0, log_evidence_incoherent, 0.0))

    return uniqs, pixels, log_bci, log_bsn
