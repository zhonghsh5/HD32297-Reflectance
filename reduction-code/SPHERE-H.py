"""SPHERE-H disk reduction and forward-model fitting.

Source: SPHERE-H/reduction/run.py in the parent scientific project.
Initial science-cube axes: wavelength channel, exposure, y, x.

Bundled NMF and DebrisDiskFM modules are located relative to this file.
Data and output paths are relative to the process working directory. Run from
the original reduction workspace with raw inputs and any required restart
products. See README.md for requirements.
Top-level execution starts NMF/MCMC calculations and writes output files;
importing this script also runs the pipeline.
"""

import os


os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import numpy as np
import jax
import jax.numpy as jnp
import time
from jax import jit
from jax import vmap

jax.config.update("jax_enable_x64", True)

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(REPOSITORY_ROOT / "NMF_imagingJAX-main-negative-data"))
import nmf_imagingJAX as nmf_imaging

sys.path.insert(0, str(REPOSITORY_ROOT / "DebrisDiskFM-master"))
import debrisdiskfm
from astropy.io import fits
import cv2

import gc
from astropy.stats import SigmaClip

# Data cropping, channel selection, and valid-pixel region
r_min = 18
r_max = 150
cut = 40
data = fits.getdata("../../../2016-12-19-IRDIS/products/science_cube.fits")[
    :, :, cut:-cut, cut:-cut
]
angle_array = fits.getdata("../../../2016-12-19-IRDIS/products/science_derot.fits")
wave_array = fits.getdata("../../../2016-12-19-IRDIS/products/wavelength.fits")

data = np.delete(data, 33, axis=1)
angle_array = np.delete(angle_array, 33, axis=0)
print(data.shape)


def smooth_mask_edges(mask, iterations=1):
    """Erode the valid region with a 3-by-3 elliptical kernel.

    Return a floating-point mask containing zeros and ones. iterations controls
    the number of erosions; this shrinks the valid region without smoothing.
    """
    # Define an elliptical structuring element.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Erode the mask.
    eroded_mask = cv2.erode(mask, kernel, iterations=iterations)
    return np.where(eroded_mask > 0.0, 1.0, 0.0)


for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        mask = np.ones_like(data[i, j])
        mask[np.isnan(data[i, j])] = 0
        mask = smooth_mask_edges(mask, iterations=2)
        data[i, j][np.where(mask == 0)] = np.nan
        index = np.where(data[i, j] > 5 * np.nanpercentile(data[i, j], 99))
        data[i, j][index] = np.nan
        index = np.where(data[i, j] < np.nanpercentile(data[i, j], 0.01))
        data[i, j][index] = np.nan

mask = debrisdiskfm.dependencies.annulusMask(
    data.shape[-1],
    cen_y=data.shape[-1] / 2 - 1 / 2,
    cen_x=data.shape[-1] / 2 - 1 / 2,
    r_in=r_min,
    r_out=r_max,
)
data[:, :, mask == 0] = np.nan


def trans_image(img, angle_deg=0, scale=1):
    """Rotate and scale sampling coordinates about the image center.

    Return a two-dimensional image with the same shape as img. angle_deg is in
    degrees; scale multiplies sampling coordinates, not output dimensions.
    Bilinear interpolation retains the original index-clipping boundary rules.
    """
    angle_rad = jnp.deg2rad(angle_deg)
    cos_a = jnp.cos(angle_rad)
    sin_a = jnp.sin(angle_rad)

    h, w = img.shape

    # Generate grid coordinates for the output image.
    y, x = jnp.meshgrid(jnp.arange(h) - (h - 1) / 2, jnp.arange(w) - (w - 1) / 2, indexing="ij")
    x_shifted = (x.flatten()) * scale
    y_shifted = (y.flatten()) * scale

    x_rot = cos_a * x_shifted + sin_a * y_shifted + (w - 1) / 2
    y_rot = -sin_a * x_shifted + cos_a * y_shifted + (h - 1) / 2

    # Bilinear interpolation
    def bilinear_interp(img, x, y):
        """Sample img at floating-point (x, y), clipping neighbor indices to image bounds."""
        x0 = jnp.floor(x).astype(int)
        x1 = x0 + 1
        y0 = jnp.floor(y).astype(int)
        y1 = y0 + 1

        x0 = jnp.clip(x0, 0, w - 1)
        x1 = jnp.clip(x1, 0, w - 1)
        y0 = jnp.clip(y0, 0, h - 1)
        y1 = jnp.clip(y1, 0, h - 1)

        Ia = img[y0, x0]
        Ib = img[y1, x0]
        Ic = img[y0, x1]
        Id = img[y1, x1]

        wa = (x1 - x) * (y1 - y)
        wb = (x1 - x) * (y - y0)
        wc = (x - x0) * (y1 - y)
        wd = (x - x0) * (y - y0)

        return wa * Ia + wb * Ib + wc * Ic + wd * Id

    rotated_flat = bilinear_interp(img, x_rot, y_rot)
    rotated_img = rotated_flat.reshape(h, w)

    return rotated_img


def _convolution_image_filter(img: jnp.ndarray, kernel: jnp.ndarray):
    """
    Filter img with kernel
    Args:
        img (np.ndarray): Shape (fov dim 1, fov dim 2). Image to be filtered
        kernel (np.ndarray): Shape (k1, k1). Kernel for filtering
    Returns:
        filtered_img (np.ndarray): Shape (fov dim 1, fov dim 2).
    """
    img_padded = jnp.pad(
        img,
        (
            ((kernel.shape[0]) // 2, (kernel.shape[0]) // 2),
            ((kernel.shape[1]) // 2, (kernel.shape[1]) // 2),
        ),
        mode="empty",
    )
    filtered_frame = jax.scipy.signal.convolve(img_padded, kernel, mode="valid")

    return filtered_frame


convolution_image_filter = jit(_convolution_image_filter)


def calculate(
    x_ord,
    y_ord,
    z_ord,
    ci,
    si,
    cos_pa,
    sin_pa,
    beta_in,
    beta_out,
    Rc,
    Hr,
    g0,
    g1,
    g02,
    g12,
    coeff_g,
):
    """Multiply disk density, distance attenuation, and the two-component phase function.

    Coordinates and Rc share length units; ci/si and cos_pa/sin_pa are precomputed
    trigonometric values. g0/g1 are twice the asymmetry parameters, while g02/g12
    are the squared asymmetry parameters. Hr sets the scale in the exponent.
    Return the intensity contribution at each sample; Image_func sums along
    the line of sight.
    """

    yy = y_ord * (cos_pa) - z_ord * (sin_pa)
    # Disk midplane y coordinate
    zz = y_ord * (sin_pa) + z_ord * (cos_pa)

    yy_dy2 = yy * yy

    xx = (x_ord * ci) + zz * si
    # Disk midplane x coordinate
    xx2 = xx * xx

    d1_2 = yy_dy2 + xx2
    d1 = jnp.sqrt(d1_2)

    zz_new = zz * ci - (x_ord * si)
    # Height above the disk midplane
    zz_new2 = zz_new * zz_new

    expo = (zz_new2) / (d1_2)

    d2 = xx2 + yy_dy2 + zz_new2

    output_cosphi = x_ord / jnp.sqrt(d2)
    scat = (1 - coeff_g) * (1 - g02) / jnp.power((1 + g02 - g0 * output_cosphi), 1.5) + coeff_g * (
        1 - g12
    ) / jnp.power((1 + g12 - g1 * output_cosphi), 1.5)

    r_over_rc = d1 / Rc
    int1 = jnp.sqrt(jnp.power(r_over_rc, beta_in) + jnp.pow(r_over_rc, beta_out))
    output_density = 1 / int1 / d2 * jnp.exp((-expo / Hr))
    return output_density * scat


jnp_calculate_filter = jit(calculate)
jnp_calculate_batch = jit(
    vmap(
        jnp_calculate_filter,
        in_axes=(
            0,
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        out_axes=(0),
    )
)


@jax.jit
def Image_func(Rc=70.0, beta_in=7.5, beta_out=-1.0, inc=88.0, pa=47.6, Hr=1e-4, g=(0.0, 0.0, 0.0)):
    """Generate a disk image by averaging four subpixel line-of-sight integrals.

    Use the global sampling grid. inc and pa are in degrees; g contains
    (g0, g1, coeff_g). Hr enters the density exponent directly; compute_loss and
    compute_flux square the fitted thickness parameter before calling this function.
    Depend on global x/y/z, dim, sampling, and factor. The output has not yet
    been convolved with the PSF.
    """
    incl = jnp.radians(90 - inc)
    ci, si = jnp.cos(incl), jnp.sin(incl)
    pa_rad = jnp.radians(90 - pa)
    cos_pa, sin_pa = jnp.cos(pa_rad), jnp.sin(pa_rad)

    Image = 0.0
    for delta_y in jnp.array([-0.25, 0.25], dtype=jnp.float32):
        for delta_z in jnp.array([-0.25, 0.25], dtype=jnp.float32):
            output_density = jnp_calculate_batch(
                x,
                y + factor * delta_y,
                z + factor * delta_z,
                jnp.float32(ci),
                jnp.float32(si),
                jnp.float32(cos_pa),
                jnp.float32(sin_pa),
                jnp.float32(-2 * beta_in),
                jnp.float32(-2 * beta_out),
                jnp.float32(Rc),
                jnp.float32(Hr),
                2 * g[0],
                2 * g[1],
                g[0] ** 2,
                g[1] ** 2,
                g[2],
            )
            output_density = output_density.reshape(dim, sampling, dim, sampling, -1).mean(
                axis=(1, 3)
            )

            Image = Image + jnp.nansum(output_density, axis=-1)
    return Image / 4


def compute_loss(Rc, beta_in, beta_out, Hr, g0, g1, coeff_g):
    """Return the negative rounded weighted sum of squared model residuals.

    Use the script's data, PSF, residual, and weight_disk. Fit nonnegative flux
    coefficients per channel before evaluating the PSF-convolved model's loss.
    Preserve the original rounding; no Gaussian-likelihood factor of 1/2 is applied.
    """
    Image = Image_func(
        Rc=Rc, beta_in=beta_in, beta_out=beta_out, Hr=Hr**2, g=np.array([g0, g1, coeff_g])
    )
    model = np.zeros((data.shape[0], data.shape[-1], data.shape[-1]))
    for j in range(data.shape[0]):
        model[j] = convolution_image_filter(Image, PSF[j])

    flux_down = jnp.sum(model[:, jnp.newaxis] ** 2 * weight_disk, axis=(1, 2, 3))
    flux_up = jnp.sum(model[:, jnp.newaxis] * residual * weight_disk, axis=(1, 2, 3))
    flux = jnp.where(flux_up > 0, flux_up / flux_down, 0.0)
    loss = jnp.sum(
        (residual - model[:, jnp.newaxis] * flux[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]) ** 2
        * weight_disk
    )
    return -np.round(loss, 0)


def compute_flux(Rc, beta_in, beta_out, Hr, g0, g1, coeff_g):
    """Fit weighted least-squares flux coefficients per channel, clipping negatives to zero.

    Use the PSF-convolved model and the same global data, PSF, and weights as
    compute_loss. Return the array of channel fluxes.
    """
    Image = Image_func(
        Rc=Rc, beta_in=beta_in, beta_out=beta_out, Hr=Hr**2, g=np.array([g0, g1, coeff_g])
    )
    model = np.zeros((data.shape[0], data.shape[-1], data.shape[-1]))
    for j in range(data.shape[0]):
        model[j] = convolution_image_filter(Image, PSF[j])

    flux_down = jnp.sum(model[:, jnp.newaxis] ** 2 * weight_disk, axis=(1, 2, 3))
    flux_up = jnp.sum(model[:, jnp.newaxis] * residual * weight_disk, axis=(1, 2, 3))
    flux = jnp.where(flux_up > 0, flux_up / flux_down, 0.0)
    return flux


# Prior bounds for fitted parameters
Rc_min = 100.0
beta_in_min = 0.1
beta_out_min = -30
Hr_min = 1.0e-2
g0_min = -0.95
g1_min = 0.0
coeff_g_min = 0.5

Rc_max = 150.0
beta_in_max = 30
beta_out_max = -0.1
Hr_max = 0.05
g0_max = 0.0
g1_max = 0.95
coeff_g_max = 1.0
condition_min = np.array(
    [
        Rc_min,
        beta_in_min,
        beta_out_min,
        Hr_min,
        g0_min,
        g1_min,
        coeff_g_min,
    ]
)
condition_max = np.array(
    [
        Rc_max,
        beta_in_max,
        beta_out_max,
        Hr_max,
        g0_max,
        g1_max,
        coeff_g_max,
    ]
)


def log_prior(cube):
    """Return zero strictly inside condition_min/condition_max, or negative infinity otherwise."""
    if np.max(cube - condition_max) < 0 and np.min(cube - condition_min) > 0:
        return 0.0
    return -np.inf


def log_probability(cube):
    """Check the prior and return its sum with compute_loss for MCMC sampling.

    cube is ordered as (Rc, beta_in, beta_out, Hr, g0, g1, coeff_g).
    """
    lp = log_prior(cube)
    if not np.isfinite(lp):
        return -np.inf

    # extract parameters
    return lp + np.float64(
        compute_loss(
            Rc=cube[0],
            beta_in=cube[1],
            beta_out=cube[2],
            Hr=cube[3],
            g0=cube[4],
            g1=cube[5],
            coeff_g=cube[6],
        )
    )


inc = 88
pa = 47.6
Rc = 129
beta_in = 3.5
beta_out = -1
Hr = 4.0e-2
g0 = -0.467
g1 = 0.696
coeff_g = 0.898


import emcee

# Loop over disk-mask widths and fit the model.
initial_width_disk = 24
stop_point = -44
for width_disk in np.arange(initial_width_disk, -100, -1):
    if width_disk > stop_point:
        continue

    print(width_disk, "width_disk")
    for n_components in np.array([8]):
        jax.clear_caches()

        sigma_r = fits.getdata("../photometry-stellar/save_parameters_all.fits")[:, -1, 3]
        print(sigma_r.shape)

        def gaussian_model(x, y, sigma_r, x_mean, y_mean):
            """Evaluate a 2D Gaussian at (x, y), centered on (x_mean, y_mean).

            Coordinates and width sigma_r are in pixels. Use continuous-integral
            normalization; do not force the discrete grid sum to equal one.
            """
            r2 = ((x - x_mean) ** 2 + (y - y_mean) ** 2) / sigma_r**2 / 2
            return np.exp(-r2) / sigma_r**2 / 2 / np.pi

        window_size = 15
        PSF = np.zeros((data.shape[0], window_size * 2 + 1, window_size * 2 + 1))
        for i in range(data.shape[0]):
            PSF[i] = gaussian_model(
                np.meshgrid(np.arange(window_size * 2 + 1), np.arange(window_size * 2 + 1))[0],
                np.meshgrid(np.arange(window_size * 2 + 1), np.arange(window_size * 2 + 1))[1],
                sigma_r[i],
                window_size,
                window_size,
            )
            PSF[i] /= np.sum(PSF[i])
        PSF = jnp.array(PSF)
        print(PSF.shape)
        flux = np.zeros(PSF.shape[0])
        distance = 133
        los_factor = 1.0
        dim = 400 - 2 * cut
        sampling = 2
        pixscale = 0.01225

        # Set up the initial coordinate system.
        npts = int(
            np.floor(dim * sampling)
        )  # The number of pixels to use in the final image directions
        npts_los = int(los_factor * npts)  # The number of points along the line of sight

        factor = (
            pixscale * distance
        ) / sampling  # A multiplicative factor determined by the sampling.

        psfcenx = npts / 2 - 1 / 2
        psfceny = npts / 2 - 1 / 2

        print(factor, psfcenx, psfceny)
        z, y, x = np.indices([npts, npts, npts_los], dtype=np.float64)
        x = (jax.device_put(x)).astype(jnp.float32)
        y = (jax.device_put(y)).astype(jnp.float32)
        z = (jax.device_put(z)).astype(jnp.float32)
        x -= npts_los / 2.0
        x *= factor / los_factor
        y -= psfcenx
        z -= psfceny
        y *= factor
        z *= factor
        if width_disk != initial_width_disk:
            Rc = 129 + np.random.uniform(-1, 1) * 5
            beta_in = 3.5 + np.random.uniform(-1, 1) * 1
            beta_out = -1 + np.random.uniform(-1, 1) * 1
            Hr = 1.93e-2 + np.random.uniform(-1, 1) * 0.01
            g0 = -0.467 + np.random.uniform(-1, 1) * 0.2
            g1 = 0.696 + np.random.uniform(-1, 1) * 0.2
            coeff_g = 0.898 + +np.random.uniform(-1, 1) * 0.2

            filename = "disk-width-" + str(width_disk) + "-components-" + str(n_components) + ".h5"
            backend = emcee.backends.HDFBackend(filename)

            pos = np.array([Rc, beta_in, beta_out, Hr, g0, g1, coeff_g])

            ndim = pos.shape[0]
            nwalkers = ndim * 8

            # MCMC sampling and chain storage
            sampler = emcee.EnsembleSampler(
                nwalkers, ndim, log_probability, threads=1, backend=backend
            )

            pos = np.array([Rc, beta_in, beta_out, Hr, g0, g1, coeff_g])
            pos = pos + np.array([20, 5, 5, 1.0e-2, 0.2, 0.2, 0.3]) * np.random.randn(
                nwalkers, ndim
            )
            print(pos.shape)
            if width_disk < stop_point:
                if width_disk == -1000:
                    sampler.run_mcmc(
                        None,
                        10,
                        progress=True,
                    )
                else:
                    sampler.run_mcmc(
                        pos,
                        256,
                        progress=True,
                    )

                for i in range(128):
                    samples = sampler.get_chain(discard=0)
                    log_prob_samples = sampler.get_log_prob(discard=0)
                    truth_new = samples[-256:][
                        np.where(log_prob_samples[-256:] == np.nanmax(log_prob_samples[-256:]))
                    ][0]
                    error = np.nanstd(samples[-50:][~np.isinf(log_prob_samples[-50:])], axis=0)
                    truth = np.nanmedian(samples[-256:][~np.isinf(log_prob_samples[-256:])], axis=0)
                    if truth[1] >= 10 and truth_new[1] >= 10:
                        error[1] = 30
                    if truth[2] <= -10 and truth_new[2] <= -10:
                        error[2] = 30
                    if truth[-1] >= 0.99:
                        error[-3] = 1
                        error[-1] = 0.01
                    if truth[-1] <= 0.01:
                        error[-2] = 1
                        error[-1] = 0.01
                    if np.max(np.abs(truth_new - truth) / error) < 0.7:
                        break
                    else:
                        sampler.run_mcmc(None, 256, progress=True)

            if width_disk < stop_point:
                samples = sampler.get_chain(discard=10, flat=True)
                log_prob_samples = sampler.get_log_prob(discard=10, flat=True)

                mask = np.isinf(log_prob_samples)
                print(samples.shape, np.nanmax(log_prob_samples[~mask]))
                truth = samples[-256:][
                    np.where(log_prob_samples[-256:] == np.nanmax(log_prob_samples[-256:]))
                ][0]
                print(truth)

                loss_min = -np.nanmax(log_prob_samples[~mask])
                flux = compute_flux(
                    Rc=truth[0],
                    beta_in=truth[1],
                    beta_out=truth[2],
                    Hr=truth[3],
                    g0=truth[4],
                    g1=truth[5],
                    coeff_g=truth[6],
                )
                fits.writeto(
                    "./flux-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
                    np.array(flux),
                    overwrite=True,
                )

            samples = sampler.get_chain(discard=10, flat=True)
            log_prob_samples = sampler.get_log_prob(
                discard=10,
                flat=True,
            )
            mask = np.isinf(log_prob_samples)
            print(samples.shape, np.nanmax(log_prob_samples[~mask]))
            truth = samples[-256:][
                np.where(log_prob_samples[-256:] == np.nanmax(log_prob_samples[-256:]))
            ][0]
            print(truth)

            Rc = truth[0]
            beta_in = truth[1]
            beta_out = truth[2]
            Hr = truth[3]
            g0 = truth[4]
            g1 = truth[5]
            coeff_g = truth[6]

        Image = Image_func(
            Rc=Rc, beta_in=beta_in, beta_out=beta_out, Hr=Hr**2, g=np.array([g0, g1, coeff_g])
        )
        model_disk = np.zeros(data.shape)
        model_disk_psf = np.zeros((data.shape[0], data.shape[-1], data.shape[-2]))
        for j in range(data.shape[0]):
            model_disk_psf[j] = convolution_image_filter(Image, PSF[j])
        for j in range(data.shape[0]):
            for i in range(data.shape[1]):
                model_disk[j, i] = np.array(
                    trans_image(jnp.array(model_disk_psf[j]), angle_deg=-angle_array[i])
                )

        del x, y, z
        gc.collect()
        jax.clear_caches()

        if width_disk != initial_width_disk:
            flux = np.array(
                fits.getdata("./flux-" + str(n_components) + "-width-" + str(width_disk) + ".fits")
            )

        time.sleep(10)
        threshold_num = n_components

        height_mask = width_disk / 2
        height_center = width_disk
        if width_disk <= 5:
            height_mask = 5 * 14.14 / 12.25
            height_center = 5 * 14.14 / 12.25
        half_height = height_mask / 2
        half_height_center = height_center / 2

        width = 400
        width_center = 60
        half_width = width / 2
        half_width_center = width_center / 2

        points_10 = np.array(
            [
                [-half_width, -half_height + 4],  # 1. Lower left (narrow)
                [-half_width, half_height + 4],  # 2. Upper left (narrow)
                [-half_width_center, half_height_center + 4],  # 3. Upper center (wide)
                [half_width_center, half_height_center + 4],  # 4. Upper center (wide)
                [half_width, half_height + 4],  # 5. Upper right (narrow)
                [half_width, -half_height + 4],  # 6. Lower right (narrow)
                [half_width_center, -half_height_center + 4],  # 7. Lower center (wide)
                [-half_width_center, -half_height_center + 4],  # 8. Lower center (wide)
            ]
        )

        points_10 += data.shape[-1] / 2 - 1 / 2
        points_10 = points_10.reshape((-1, 1, 2))
        center_ro = (data.shape[-1] / 2 - 1 / 2, data.shape[-1] / 2 - 1 / 2)

        mask = np.zeros(data.shape[-2:], dtype=np.float32)
        M = cv2.getRotationMatrix2D(center_ro, 90.0 - 47.6, 1)
        point1 = np.array([])
        for xy in points_10:
            xy = np.append(xy, 1)
            xy = M.dot(xy)
            point1 = np.append(point1, xy)
        point1 = point1.reshape((-1, 1, 2))
        point1 = np.int_(point1)
        cv2.fillPoly(mask, [point1], 1)
        mask_test = 1.0 - mask
        mask_test[mask_test == 0] = np.nan

        mask_disk = np.ones(data.shape[1:], dtype=np.float64)
        for i in range(data.shape[1]):
            mask = np.zeros(mask_disk.shape[-2:], dtype=np.float64)
            M = cv2.getRotationMatrix2D(center_ro, angle_array[i] + 90.0 - 47.6, 1)
            point1 = np.array([])
            for xy in points_10:
                xy = np.append(xy, 1)
                xy = M.dot(xy)
                point1 = np.append(point1, xy)
            point1 = point1.reshape((-1, 1, 2))
            point1 = np.int_(point1)
            cv2.fillPoly(mask, [point1], 1)
            mask_disk[i] *= 1.0 - np.copy(mask)

            mask = np.zeros(mask_disk[0].shape, dtype=np.float64)
            M = cv2.getRotationMatrix2D(center_ro, angle_array[i] - 114, 1)
            point1 = np.array([])
            for xy in points_10:
                xy = np.append(xy, 1)
                xy = M.dot(xy)
                point1 = np.append(point1, xy)
            point1 = point1.reshape((-1, 1, 2))
            point1 = np.int_(point1)
            cv2.fillPoly(mask, [point1], 1)
            mask_disk[i] *= 1 - np.copy(mask)

        mask_disk = np.ones_like(data) * mask_disk
        mask_disk[np.isnan(data)] = 0
        mask_disk = np.where(mask_disk > 0, 1.0, 0.0) * 1.0
        mask_data = np.where(np.isnan(data), 0.0, 1.0)
        data_error = np.abs(data) ** 0.5
        data_error[data <= 0] = np.nanpercentile(data_error, 95) * 5

        for iter_compononets_iter in range(3):
            input_data = (
                np.copy(data) * 1.0 - model_disk * flux[:, np.newaxis, np.newaxis, np.newaxis]
            )
            mask_disk[np.isnan(input_data)] = 0
            input_data[np.isnan(input_data)] = 0

            input_data[np.isnan(data_error)] = 0
            mask_disk[np.isnan(data_error)] = 0
            data_error[np.isnan(data_error)] = np.nanpercentile(data_error, 95) * 5

            model = np.zeros_like(input_data, dtype=np.float64)
            for j in range(data.shape[0]):
                mask_input = np.where(
                    np.sum(mask_disk[j] * mask_data[j], axis=(0)) <= threshold_num, 0.0, 1.0
                )
                # Fit NMF components and coefficients.
                components, coeffs = nmf_imaging.NMFcomponents(
                    input_data[j],
                    ref_err=data_error[j],
                    mask=mask_disk[j] * mask_input * mask_data[j],
                    n_components=n_components,
                    maxiters=1e6,
                    oneByOne=True,
                    coefsAlso=True,
                    path_save="./width_disk_test_" + str(width_disk) + "_run_",
                )
                for i in range(n_components):
                    model[j] += np.array(coeffs[i])[:, np.newaxis, np.newaxis] * components[i]

            residual = data - model - model_disk * flux[:, np.newaxis, np.newaxis, np.newaxis]
            residual_copy = np.zeros_like(residual)
            for j in range(data.shape[0]):
                for i in range(data.shape[1]):
                    residual_copy[j, i, :, :] = (
                        np.array(trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i]))
                        - np.array(
                            trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i])
                        )
                        - model_disk_psf[j] * flux[j]
                    )
            sigclip = SigmaClip(sigma=5, maxiters=None, cenfunc="median", stdfunc="std")
            filtered_res = sigclip(
                residual_copy,
                axis=1,
                masked=True,
                copy=True,
            )
            mask_filtered = filtered_res.mask
            residual_copy[np.where(mask_filtered)] = np.nan

            for j in range(data.shape[0]):
                for i in range(data.shape[1]):
                    residual_copy[j, i, :, :] = np.array(
                        trans_image(jnp.array(residual_copy[j, i, :, :]), angle_deg=-angle_array[i])
                    )

            if iter_compononets_iter != 2:
                mask_data = np.where(np.isnan(residual_copy), 0.0, 1.0)
                data_error = np.nanstd(
                    np.where(mask_data * mask_disk == 0, np.nan, residual), axis=1, keepdims=True
                ) * np.ones_like(data)
                data_error[np.where(data_error == 0)] = np.nanpercentile(data_error, 95) * 5
                data_error[np.where(mask_disk == 0)] = np.nanpercentile(data_error, 95) * 5

            del residual_copy, residual

        residual_pos_test = np.zeros_like(data, dtype=np.float64)
        residual_neg_test = np.zeros_like(data, dtype=np.float64)

        for i in range(data.shape[1]):
            for j in range(data.shape[0]):
                residual_pos_test[j, i, :, :] = -np.array(
                    trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i] + 90)
                ) + np.array(
                    trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i] + 90)
                )
                residual_neg_test[j, i, :, :] = -np.array(
                    trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i] - 90)
                ) + np.array(
                    trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i] - 90)
                )

        mask_disk = np.ones(data.shape[1:], dtype=np.float64)
        for i in range(data.shape[1]):
            mask = np.zeros(mask_disk.shape[-2:], dtype=np.float64)
            M = cv2.getRotationMatrix2D(center_ro, angle_array[i] + 90.0 - 47.6, 1)
            point1 = np.array([])
            for xy in points_10:
                xy = np.append(xy, 1)
                xy = M.dot(xy)
                point1 = np.append(point1, xy)
            point1 = point1.reshape((-1, 1, 2))
            point1 = np.int_(point1)
            cv2.fillPoly(mask, [point1], 1)
            mask_disk[i] *= 1.0 - np.copy(mask)

        mask_disk = np.ones_like(data) * mask_disk
        mask_disk[np.isnan(data)] = 0
        mask_disk = np.where(mask_disk > 0, 1.0, 0.0) * 1.0
        mask_data = np.where(np.isnan(data), 0.0, 1.0)
        data_error = np.abs(data) ** 0.5
        data_error[data <= 0] = np.nanpercentile(data_error, 95) * 5

        for iter_compononets_iter in range(3):
            input_data = (
                np.copy(data) * 1.0 - model_disk * flux[:, np.newaxis, np.newaxis, np.newaxis]
            )
            mask_disk[np.isnan(input_data)] = 0
            input_data[np.isnan(input_data)] = 0

            input_data[np.isnan(data_error)] = 0
            mask_disk[np.isnan(data_error)] = 0
            data_error[np.isnan(data_error)] = np.nanpercentile(data_error, 95) * 5

            model = np.zeros_like(input_data, dtype=np.float64)
            for j in range(data.shape[0]):
                mask_input = np.where(
                    np.sum(mask_disk[j] * mask_data[j], axis=(0)) <= threshold_num, 0.0, 1.0
                )
                components, coeffs = nmf_imaging.NMFcomponents(
                    input_data[j],
                    ref_err=data_error[j],
                    mask=mask_disk[j] * mask_input * mask_data[j],
                    n_components=n_components,
                    maxiters=1e6,
                    oneByOne=True,
                    coefsAlso=True,
                    path_save="./width_disk_" + str(width_disk) + "_run_",
                )
                for i in range(n_components):
                    model[j] += np.array(coeffs[i])[:, np.newaxis, np.newaxis] * components[i]

            residual = data - model - model_disk * flux[:, np.newaxis, np.newaxis, np.newaxis]
            residual_copy = np.zeros_like(residual)
            for j in range(data.shape[0]):
                for i in range(data.shape[1]):
                    residual_copy[j, i, :, :] = (
                        np.array(trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i]))
                        - np.array(
                            trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i])
                        )
                        - model_disk_psf[j] * flux[j]
                    )
            sigclip = SigmaClip(sigma=5, maxiters=None, cenfunc="median", stdfunc="std")
            filtered_res = sigclip(
                residual_copy,
                axis=1,
                masked=True,
                copy=True,
            )
            mask_filtered = filtered_res.mask
            residual_copy[np.where(mask_filtered)] = np.nan

            for j in range(data.shape[0]):
                for i in range(data.shape[1]):
                    residual_copy[j, i, :, :] = np.array(
                        trans_image(jnp.array(residual_copy[j, i, :, :]), angle_deg=-angle_array[i])
                    )

            if iter_compononets_iter != 2:
                mask_data = np.where(np.isnan(residual_copy), 0.0, 1.0)
                data_error = np.nanstd(
                    np.where(mask_data * mask_disk == 0, np.nan, residual), axis=1, keepdims=True
                ) * np.ones_like(data)
                data_error[np.where(data_error == 0)] = np.nanpercentile(data_error, 95) * 5
                data_error[np.where(mask_disk == 0)] = np.nanpercentile(data_error, 95) * 5

            del residual_copy, residual

        residual_pos = np.zeros_like(data, dtype=np.float64)
        residual_neg = np.zeros_like(data, dtype=np.float64)

        for i in range(data.shape[1]):
            for j in range(data.shape[0]):
                residual_pos[j, i, :, :] = -np.array(
                    trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i] + 90)
                ) + np.array(
                    trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i] + 90)
                )
                residual_neg[j, i, :, :] = -np.array(
                    trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i] - 90)
                ) + np.array(
                    trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i] - 90)
                )
        residual_pos = np.abs(residual_pos_test - residual_pos)
        residual_neg = np.abs(residual_neg_test - residual_neg)
        chi2_bias = np.where(residual_pos > residual_neg, residual_pos**2, residual_neg**2)
        residual = np.zeros_like(data, dtype=np.float64)
        for j in range(data.shape[0]):
            for i in range(data.shape[1]):
                residual[j, i, :, :] = (
                    np.array(trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i]))
                    - np.array(trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i]))
                    - np.array(model_disk_psf[j]) * flux[j]
                )
        residual = np.array(residual)
        sigclip = SigmaClip(sigma=5, maxiters=None, cenfunc="median", stdfunc="std")
        filtered_res = sigclip(
            residual,
            axis=1,
            masked=True,
            copy=True,
        )
        mask_filtered = filtered_res.mask
        residual[np.where(mask_filtered)] = np.nan
        residual *= np.where(
            np.sum(np.where(np.isnan(residual), 0.0, 1.0), axis=1, keepdims=True) < 5, np.nan, 1.0
        )
        fits.writeto(
            "./residual-sum-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            np.sum(np.nanmedian(residual, axis=1), axis=0),
            overwrite=True,
        )

        fits.writeto(
            "./residual-sum-mask-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            np.sum(np.nanmedian(residual, axis=1), axis=0) * mask_test,
            overwrite=True,
        )
        fits.writeto(
            "./residual-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            np.nanmedian(residual, axis=1),
            overwrite=True,
        )
        fits.writeto(
            "./residual-all-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            residual,
            overwrite=True,
        )

        fits.writeto(
            "./model-disk-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            np.array(model_disk_psf) * flux[:, np.newaxis, np.newaxis],
            overwrite=True,
        )

        error = (
            jnp.nanstd(residual, axis=1, keepdims=True) ** 2 * jnp.ones_like(residual) + chi2_bias
        )
        weight_disk = jnp.where(jnp.isnan(residual), 0.0, 1 / error)
        weight_disk = jnp.where(
            jnp.sum(jnp.where(jnp.isnan(residual), 0.0, 1.0), axis=1, keepdims=True)
            * jnp.ones_like(residual)
            < 7,
            0.0,
            weight_disk,
        )

        residual = np.zeros_like(data, dtype=np.float64)
        for j in range(data.shape[0]):
            for i in range(data.shape[1]):
                residual[j, i, :, :] = -np.array(
                    trans_image(jnp.array(model[j, i, :, :]), angle_deg=angle_array[i])
                ) + np.array(trans_image(jnp.array(data[j, i, :, :]), angle_deg=angle_array[i]))
        residual = np.array(residual)
        sigclip = SigmaClip(sigma=5, maxiters=None, cenfunc="median", stdfunc="std")
        filtered_res = sigclip(
            residual,
            axis=1,
            masked=True,
            copy=True,
        )
        mask_filtered = filtered_res.mask
        residual[np.where(mask_filtered)] = np.nan
        residual *= np.where(
            np.sum(np.where(np.isnan(residual), 0.0, 1.0), axis=1, keepdims=True) < 5, np.nan, 1.0
        )
        fits.writeto(
            "./residual-disk-sum-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            np.sum(np.nanmedian(residual, axis=1), axis=0),
            overwrite=True,
        )
        fits.writeto(
            "./residual-disk-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            np.nanmedian(residual, axis=1),
            overwrite=True,
        )
        fits.writeto(
            "./residual-disk-all-" + str(n_components) + "-width-" + str(width_disk) + ".fits",
            residual,
            overwrite=True,
        )

        mask_inner = np.where(np.isnan(np.array(residual)), 0.0, 1.0)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                mask_inner[i, j] *= smooth_mask_edges(mask_inner[i, j], iterations=5)
        weight_disk *= jnp.array(mask_inner)
        weight_disk = jnp.where(jnp.isnan(residual), 0.0, weight_disk)
        residual = jnp.where(jnp.isnan(residual), 0.0, residual)
        residual = jnp.where(jnp.isnan(weight_disk), 0.0, residual)
        weight_disk = jnp.where(jnp.isnan(weight_disk), 0.0, weight_disk)
