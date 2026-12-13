"""GPI-K1 disk photometry: photometry-disk-0.8.

Workflow: read residuals and noise, match spatial resolution, construct disk
and background apertures, then save photometry.
Actual aperture boundaries in pixels:
    inner_edge = 0.8 / 14.14 * 1000.0
    outer_edge = 0.9 / 14.14 * 1000.0
Use the boundaries defined in the code.
The disk_flux axes are statistic, four directions, and wavelength channel.
Statistic indices 0/1/2/3 contain wavelength, mean pixel flux, background-aperture
scatter, and propagated pixel uncertainty, respectively.
Default inputs are in the repository root, two levels above this script's
directory. Outputs default
to this script's directory. Importing this file does not run the analysis.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.convolution import convolve
from astropy.io import fits

SCRIPT_DIR = Path(__file__).resolve().parent


def annulus_mask(width, r_in, r_out=None, width_x=None, cen_y=None, cen_x=None):
    """Return a float mask with inclusive inner and outer radii, in pixels."""
    if width_x is None:
        width_x = width
    if cen_y is None:
        cen_y = (width - 1) / 2.0
    if cen_x is None:
        cen_x = (width_x - 1) / 2.0
    y, x = np.indices((width, width_x))
    radius_squared = (y - cen_y) ** 2 + (x - cen_x) ** 2
    valid = radius_squared >= np.max([0, r_in]) ** 2
    if r_out is not None:
        valid &= radius_squared <= r_out**2
    return valid.astype(float)


def main():
    """Measure one instrument using local input data and save its photometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=SCRIPT_DIR.parent.parent,
        help="directory containing stellar, wave, images-use, and images-use-std",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="output directory (default: beside this script)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    required_inputs = (
        'stellar/GPI-K1-mean.fits',
        'images-use/GPI-K1.fits',
        'images-use-std/GPI-K1-std.fits',
        'wave/GPI-K1.fits',
    )
    for relative in required_inputs:
        if not (data_dir / relative).is_file():
            parser.error(f"Required input does not exist: {data_dir / relative}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Target Gaussian sigma (pixels) and original PSF widths for each channel
    max_resolution = 2.5
    print(max_resolution)

    def gaussian_model(
        fwhm_r,
        data_shape,
    ):
        """Return a centered Gaussian kernel of data_shape with a discrete sum of one.

        The historical parameter fwhm_r represents variance sigma² in pixel², not FWHM.
        The caller passes the target variance minus the original PSF variance;
        this difference must be positive.
        """
        y, x = np.indices(data_shape)
        r2 = ((x - np.mean(x)) ** 2 + (y - np.mean(y)) ** 2) / fwhm_r / 2
        return np.exp(-r2) / np.sum(np.exp(-r2))

    sigma_r = fits.getdata(data_dir / "stellar" / "GPI-K1-mean.fits")[0, 5:-6, 0, 3]
    print(sigma_r.shape)

    for iter_components in np.array([12]):
        res_GPI_K1 = fits.getdata(data_dir / "images-use" / "GPI-K1.fits")
        # res_GPI_K1 = np.abs(res_GPI_K1)

        res_GPI_K1_std = fits.getdata(data_dir / "images-use-std" / "GPI-K1-std.fits")
        res_GPI_K1_std = res_GPI_K1_std**2
        wave_K1 = fits.getdata(data_dir / "wave" / "GPI-K1.fits")[5:-6]  # [2:-2]

        # wave_K1 = np.delete(wave_K1,-2,axis = 0)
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

        for i in range(res_GPI_K1.shape[0]):
            mask = np.ones_like(res_GPI_K1[i])
            mask[np.isnan(res_GPI_K1[i])] = 0
            mask = smooth_mask_edges(mask, iterations=5)
            res_GPI_K1[i][np.where(mask == 0)] = np.nan

        for i in range(res_GPI_K1.shape[0]):
            res_GPI_K1[i] = np.fliplr(res_GPI_K1[i])
            res_GPI_K1_std[i] = np.fliplr(res_GPI_K1_std[i])

        fits.writeto(output_dir / ('./res_GPI_K1.fits'), res_GPI_K1, overwrite=True)

        r_min = 8
        r_max = 140
        mask = annulus_mask(
            res_GPI_K1.shape[-1],
            cen_x=res_GPI_K1.shape[-1] / 2 - 1 / 2,
            cen_y=res_GPI_K1.shape[-1] / 2 - 1 / 2,
            r_in=r_min + 3,
            r_out=r_max,
        )
        res_GPI_K1[:, mask == 0] = np.nan

        res_GPI_K1_std[np.isnan(res_GPI_K1)] = np.nan
        res_GPI_K1[np.isnan(res_GPI_K1_std)] = np.nan

        print(np.max(max_resolution**2 - sigma_r**2), 'max_resolution')

        for i in range(res_GPI_K1.shape[0]):
            # disk_convol_all[i] = np.copy(res_VLT_YJ[i])
            kernel = gaussian_model(
                max_resolution**2 - sigma_r[i] ** 2,
                [15, 15],
            )
            res_GPI_K1[i] = np.array(
                [
                    convolve(
                        res_GPI_K1[i],
                        kernel,
                        normalize_kernel=True,
                        preserve_nan=True,
                        fill_value=np.nan,
                    )
                ]
            )[0]
            res_GPI_K1_std[i] = np.array(
                [
                    convolve(
                        res_GPI_K1_std[i],
                        kernel,
                        normalize_kernel=True,
                        preserve_nan=True,
                        fill_value=np.nan,
                    )
                ]
            )[0]

        fits.writeto(output_dir / ('./res_GPI_K1.fits'), res_GPI_K1, overwrite=True)

        # Copy the image and mask the disk region to measure background apertures.
        disk_convol_all = np.copy(res_GPI_K1)
        disk_convol_all_std = np.copy(res_GPI_K1_std)

        width_disk = 24
        width = 280
        width_center = 60
        half_width = width / 2
        half_width_center = width_center / 2

        height_mask = width_disk / 2  # 12
        height_center = width_disk  # 24
        half_height = height_mask / 2
        half_height_center = height_center / 2

        points_10 = np.array(
            [
                [-half_width, -half_height],  # 1. Lower left (narrow)
                [-half_width, half_height],  # 2. Upper left (narrow)
                [-half_width_center, half_height_center],  # 3. Upper center (wide)
                [half_width_center, half_height_center],  # 4. Upper center (wide)
                [half_width, half_height],  # 5. Upper right (narrow)
                [half_width, -half_height],  # 6. Lower right (narrow)
                [half_width_center, -half_height_center],  # 7. Lower center (wide)
                [-half_width_center, -half_height_center],  # 8. Lower center (wide)
            ]
        )
        points_10 += res_GPI_K1.shape[-1] / 2 - 1 / 2
        points_10 = points_10.reshape((-1, 1, 2))

        center_ro = (res_GPI_K1.shape[-1] / 2 - 1 / 2, res_GPI_K1.shape[-1] / 2 - 1 / 2)
        # for i in range(data.shape[1]):
        # print(i)
        mask_disk = np.zeros(res_GPI_K1.shape[-2:], dtype=np.float64)
        # mask = np.zeros(mask_disk[0].shape, dtype=np.float64)
        M = cv2.getRotationMatrix2D(center_ro, 90 - 47.6, 1)
        point1 = np.array([])
        for xy in points_10:
            xy = np.append(xy, 1)
            xy = M.dot(xy)
            point1 = np.append(point1, xy)
        point1 = point1.reshape((-1, 1, 2))
        point1 = np.int_(point1)

        cv2.fillPoly(mask_disk, [point1], 1)
        mask_disk[mask_disk == 0] = np.nan
        mask_disk[~np.isnan(mask_disk)] = 1
        disk_convol_all[:, mask_disk == 1] = np.nan
        disk_convol_all_std[:, mask_disk == 1] = np.nan

        # Background rotation angles and photometric apertures in four directions
        angle_array = np.array(
            [
                0,
                -170,
                -160,
                -150,
                -140,
                -130,
                -120,
                -110,
                -100,
                -90,
                -80,
                -70,
                -60,
                -50,
                -40,
                -30,
                -20,
                -10,
                10,
                20,
                30,
                40,
                50,
                60,
                70,
                80,
                90,
                100,
                110,
                120,
                130,
                140,
                150,
                160,
                170,
            ]
        )
        # position_rc = np.array([1.15, 1.00, 0.85, 0.70, -0.70, -0.85, -1.00, -1.15])
        mask_aperture = np.zeros(
            (
                4,  # position_rc.shape[0],
                angle_array.shape[0],
                res_GPI_K1.shape[-1],
                res_GPI_K1.shape[-1],
            )
        )

        center_ro = (res_GPI_K1.shape[-1] / 2 - 1 / 2, res_GPI_K1.shape[-1] / 2 - 1 / 2)
        for k in range(4):
            # for k in np.array([0,1]):
            # for i in range(mask_aperture.shape[0]//4):#position_rc.shape[0]):
            for j in range(angle_array.shape[0]):
                # rc = 0.75*1e3/14.14
                # positions = np.array([ - rc + res_GPI_K1.shape[-1]/2 - 1/2, res_GPI_K1.shape[-1]/2 - 1/2])

                # center_ro = (res_GPI_K1.shape[-1]/2 - 1/2, res_GPI_K1.shape[-1]/2 - 1/2)
                M = cv2.getRotationMatrix2D(center_ro, 90 - 47.6 + angle_array[j] + k * 90, 1)

                # Convert arcsecond boundaries to pixels; the target resolution sets aperture width.
                inner_edge = 0.8 / 14.14 * 1e3  # (0.2+i*0.10)/14.14*1e3
                outer_edge = 0.9 / 14.14 * 1e3  # (0.3+i*0.10)/14.14*1e3
                width = max_resolution * 4  # 0.15/14.14*1e3 # 20 # 25
                half_width = width / 2
                points_10 = np.array(
                    [
                        [inner_edge, -half_width],
                        [outer_edge, -half_width],
                        [outer_edge, half_width],
                        [inner_edge, half_width],
                    ]
                )
                points_10 += res_GPI_K1.shape[-1] / 2 - 1 / 2
                points_10 = points_10.reshape((-1, 1, 2))

                mask = np.zeros(res_GPI_K1.shape[-2:], dtype=np.float64)
                point1 = np.array([])
                for xy in points_10:
                    xy = np.append(xy, 1)
                    xy = M.dot(xy)
                    point1 = np.append(point1, xy)
                point1 = point1.reshape((-1, 1, 2))
                point1 = np.int_(point1)
                cv2.fillPoly(mask, [point1], 1)
                mask_aperture[k, j] = np.copy(mask)
                # mask_aperture[i+k*mask_aperture.shape[0]//4,j]  = np.copy(mask)
                if j >= 1 and np.nansum(
                    np.where(np.nansum(mask_aperture[k, : j + 1], axis=0) >= 1.0, 1.0, 0.0)
                ) < np.nansum(mask_aperture[k, : j + 1]):
                    mask_aperture[k, j] += np.nan

        fits.writeto(
            output_dir / f"mask-aperture-GPI-K1-{iter_components}.fits",
            np.nansum(
                mask_aperture.reshape(4, -1, res_GPI_K1.shape[-1], res_GPI_K1.shape[-1]), axis=1
            ),
            overwrite=True,
        )

        # Integrated signal and valid-pixel counts: statistic × direction × rotation angle × channel
        disk_photometry = np.zeros(
            (
                2,
                4,
                angle_array.shape[0],
                res_GPI_K1.shape[0],  # res_GPI_K1.shape[1]
            )
        )

        disk_photometry[0, :, 0] = np.einsum(
            'kmn,imn->ki', mask_aperture[:, 0], np.where(np.isnan(res_GPI_K1), 0, res_GPI_K1)
        )
        disk_photometry[1, :, 0] = np.einsum(
            'kmn,imn->ki', mask_aperture[:, 0], np.where(np.isnan(res_GPI_K1), 0, 1)
        )

        disk_photometry[0, :, 1:] = np.einsum(
            'klmn,imn->kli',
            mask_aperture[:, 1:],
            np.where(np.isnan(disk_convol_all), 0, disk_convol_all),
        )
        disk_photometry[1, :, 1:] = np.einsum(
            'klmn,imn->kli', mask_aperture[:, 1:], np.where(np.isnan(disk_convol_all), 0, 1)
        )

        # Propagate input pixel errors using the original smoothing and summation methods.
        disk_photometry_std = np.zeros(
            (
                2,
                4,
                angle_array.shape[0],
                res_GPI_K1.shape[0],  # res_GPI_K1.shape[1]
            )
        )

        disk_photometry_std[0, :, 0] = (
            np.einsum(
                'kmn,imn->ki',
                mask_aperture[:, 0],
                np.where(np.isnan(res_GPI_K1_std), 0, res_GPI_K1_std),
            )
            ** 0.5
        )
        disk_photometry_std[1, :, 0] = np.einsum(
            'kmn,imn->ki', mask_aperture[:, 0], np.where(np.isnan(res_GPI_K1_std), 0, 1)
        )

        disk_photometry_std[0, :, 1:] = (
            np.einsum(
                'klmn,imn->kli',
                mask_aperture[:, 1:],
                np.where(np.isnan(disk_convol_all_std), 0, disk_convol_all_std),
            )
            ** 0.5
        )
        disk_photometry_std[1, :, 1:] = np.einsum(
            'klmn,imn->kli', mask_aperture[:, 1:], np.where(np.isnan(disk_convol_all_std), 0, 1)
        )

        # Save the 3D photometry table: statistic × four directions × wavelength channel.
        disk_flux = np.zeros((4, 4, wave_K1.shape[0]), dtype=np.float64)
        # axis 0: wavelength / mean flux / background scatter / propagated pixel error
        # axis 1: four position angles (0, 90, 180, 270 degrees relative to the disk)
        # axis 2: wavelength channel

        disk_flux[0] += wave_K1[np.newaxis]
        disk_flux[1] = (disk_photometry[0, :, 0] / disk_photometry[1, :, 0]).reshape(
            (4, wave_K1.shape[0])
        )  # flux photometry
        disk_flux[2] = np.nanstd(
            (disk_photometry[0, :, 1:] / disk_photometry[1, :, 1:]).reshape(
                (4, angle_array.shape[0] - 1, wave_K1.shape[0])
            ),
            axis=1,
        )  #
        disk_flux[3] = (disk_photometry_std[0, :, 0] / disk_photometry[1, :, 0]).reshape(
            (4, wave_K1.shape[0])
        )  # pixelwise std photometry

        fits.writeto(
            output_dir / ('./disk-flux-GPI-K1-' + str(iter_components) + '.fits'),
            disk_flux,
            overwrite=True,
        )


if __name__ == "__main__":
    main()
