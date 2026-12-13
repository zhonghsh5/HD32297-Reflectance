#!/usr/bin/env python3
"""Build calibrated GPI and SPHERE reflectance spectra for one aperture.

Run from any working directory after the six instrument scripts produce their
``disk-flux-*.fits`` files. By default, read those files beside this script and
load stellar calibrations from the parent photometry directory. Write spectra
to ``reflectance-spectrum/<aperture-directory>/`` under that parent directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits


GPI_FILES = (
    "disk-flux-GPI-J-7.fits",
    "disk-flux-GPI-H-7.fits",
    "disk-flux-GPI-K1-12.fits",
    "disk-flux-GPI-K2-14.fits",
)
SPHERE_H_FILE = "disk-flux-SPHERE-H-8.fits"
SPHERE_YJ_FILE = "disk-flux-SPHERE-YJ-7.fits"

GPI_STELLAR_SCALE = (1.92, 1.74, 2.12, 1.905)
GPI_PIXEL_SCALE_MAS = 14.14
SPHERE_H_PIXEL_SCALE_MAS = 12.25
SPHERE_YJ_PIXEL_SCALE_MAS = 7.46
MEAN_SIDES = np.array([0, 2])


def read_required(path: Path) -> np.ndarray:
    """Read required FITS data as a float array; raise FileNotFoundError if absent."""
    if not path.is_file():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return np.asarray(fits.getdata(path), dtype=float)


def mean_sides(values: np.ndarray) -> np.ndarray:
    """Return the arithmetic mean of disk sides 0 and 2."""
    return np.sum(values[MEAN_SIDES], axis=0) / 2.0


def quadrature_mean(errors: np.ndarray) -> np.ndarray:
    """Propagate independent errors through a two-sided arithmetic mean."""
    return np.sqrt(np.sum(errors[MEAN_SIDES] ** 2, axis=0)) / 2.0


def relative_error(signal: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Return elementwise error / signal, retaining NumPy inf/NaN values for zero signal."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return error / signal


def build_gpi(aperture_dir: Path, data_dir: Path) -> np.ndarray:
    """Combine J/H/K1/K2 into an N-by-3 table of wavelength, reflectance, and uncertainty.

    Retain input wavelength units; reflectance and uncertainty are in arcsec^-2.
    Preserve NaN separator rows between bands. Use disk sides at indices 0 and 2;
    select stellar calibration channels and fit quality separately for each band.
    """
    disk_bands = [read_required(aperture_dir / name) for name in GPI_FILES]
    separators = [np.full((4, 4, 1), np.nan)] * 3
    final_flux = np.concatenate(
        [
            disk_bands[0],
            separators[0],
            disk_bands[1],
            separators[1],
            disk_bands[2],
            separators[2],
            disk_bands[3],
        ],
        axis=2,
    )

    center_dirs = ("GPI-J", "GPI-H", "GPI-K1", "GPI-K2")
    slices = (slice(None), slice(None), slice(5, -6), slice(1, -5))
    stellar_arrays = []
    for instrument, channel_slice in zip(center_dirs, slices):
        data = read_required(data_dir / "stellar" / f"{instrument}-all.fits")[
            :, channel_slice, :, :
        ]
        if instrument == "GPI-J":
            data[data[:, :, 0, 3] > 1.6] = np.nan
            data[data[:, :, 0, 4] > 0.2] = np.nan
        else:
            data[data[:, :, 0, 4] > 1.0] = np.nan
        stellar_arrays.append(data)

    star_flux_parts = []
    star_error_parts = []
    for data, scale in zip(stellar_arrays, GPI_STELLAR_SCALE):
        samples = data[:, :, :, 5]
        count = np.count_nonzero(np.isfinite(samples), axis=(0, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            flux = np.nanmean(samples, axis=(0, 2)) / scale * 1.0e4
            error = np.nanstd(samples, axis=(0, 2)) / np.sqrt(count) / scale * 1.0e4
        star_flux_parts.append(flux)
        star_error_parts.append(error)

    gap = np.array([np.nan])
    star_flux = np.concatenate(
        [
            star_flux_parts[0],
            gap,
            star_flux_parts[1],
            gap,
            star_flux_parts[2],
            gap,
            star_flux_parts[3],
        ]
    )
    star_error = np.concatenate(
        [
            star_error_parts[0],
            gap,
            star_error_parts[1],
            gap,
            star_error_parts[2],
            gap,
            star_error_parts[3],
        ]
    )

    disk_signal = mean_sides(final_flux[1])
    disk_error = quadrature_mean(final_flux[3])
    reflectance = disk_signal / star_flux / GPI_PIXEL_SCALE_MAS**2
    fractional_error = np.sqrt(
        relative_error(disk_signal, disk_error) ** 2 + relative_error(star_flux, star_error) ** 2
    )
    error = np.abs(reflectance) * fractional_error
    wavelength = final_flux[0, 2]
    return np.column_stack((wavelength, 1.0e6 * reflectance, 1.0e6 * error))


def build_sphere_h(aperture_dir: Path, data_dir: Path) -> np.ndarray:
    """Combine both IRDIS wavelength planes and disk sides into a 1-by-3 reflectance table.

    Columns contain input wavelength, reflectance, and uncertainty;
    the latter two are in arcsec^-2.
    """
    disk = read_required(aperture_dir / SPHERE_H_FILE)
    # Collapse the two IRDIS wavelength planes exactly as in plot.ipynb.
    wavelength = np.mean(disk[0], axis=-1)
    disk_signal_by_side = np.mean(disk[1], axis=-1)
    disk_error_by_side = np.sqrt(np.sum(disk[3] ** 2, axis=-1)) / 2.0

    stellar = read_required(data_dir / "stellar" / "SPHERE-H.fits")
    stellar_index = 0
    star_samples = stellar[:, stellar_index, 5]
    star_flux = np.mean(star_samples)
    star_error = np.sqrt(np.sum(stellar[:, stellar_index, 1] ** 2)) / 2.0

    disk_signal = mean_sides(disk_signal_by_side)
    disk_error = quadrature_mean(disk_error_by_side)
    reflectance = disk_signal / star_flux / SPHERE_H_PIXEL_SCALE_MAS**2
    fractional_error = np.sqrt(
        relative_error(disk_signal, disk_error) ** 2 + (star_error / star_flux) ** 2
    )
    error = np.abs(reflectance) * fractional_error
    return np.array([[wavelength[2], 1.0e6 * reflectance, 1.0e6 * error]])


def build_sphere_yj(aperture_dir: Path, data_dir: Path) -> np.ndarray:
    """Build an N-by-3 YJ reflectance table using the 2026-18 stellar calibration.

    Remove the penultimate stellar channel to match the disk spectrum, then check
    that the channel counts agree. Columns contain input wavelength, reflectance,
    and uncertainty; the latter two are in arcsec^-2.
    """
    disk = read_required(aperture_dir / SPHERE_YJ_FILE)
    stellar = read_required(data_dir / "stellar" / "SPHERE-YJ.fits")
    stellar_index = 0
    star_flux = stellar[:, stellar_index, 5]
    star_error = stellar[:, stellar_index, 1]
    # The stellar file has one channel absent from the reduced YJ disk cube.
    star_flux = np.delete(star_flux, -2)
    star_error = np.delete(star_error, -2)

    disk_signal = mean_sides(disk[1])
    disk_error = quadrature_mean(disk[3])
    if disk_signal.shape != star_flux.shape:
        raise ValueError(
            "SPHERE-YJ disk and stellar spectra have different channel counts: "
            f"{disk_signal.shape} versus {star_flux.shape}"
        )
    reflectance = disk_signal / star_flux / SPHERE_YJ_PIXEL_SCALE_MAS**2
    fractional_error = np.sqrt(
        relative_error(disk_signal, disk_error) ** 2 + relative_error(star_flux, star_error) ** 2
    )
    error = np.abs(reflectance) * fractional_error
    return np.column_stack((disk[0, 2], 1.0e6 * reflectance, 1.0e6 * error))


def write_fits_atomic(path: Path, data: np.ndarray) -> None:
    """Write a .fits.tmp file in the same directory, then replace the target FITS file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    fits.writeto(temporary, data, overwrite=True)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    """Parse input/output directories and the check-only option."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="disk-flux input directory (default: beside this script)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="photometry data directory containing stellar (default: parent of script directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parent.parent
            / "reflectance-spectrum"
            / Path(__file__).resolve().parent.name
        ),
        help="reflectance output directory (default: ../reflectance-spectrum/<script directory name>)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="calculate and validate all products without writing FITS files",
    )
    return parser.parse_args()


def main() -> None:
    """Build and validate three reflectance products; write FITS unless --check is set."""
    args = parse_args()
    aperture_dir = args.directory.resolve()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()

    products = {
        "final_reflectance_GPI_mean.fits": build_gpi(aperture_dir, data_dir),
        "final_reflectance_SPHERE_mean.fits": build_sphere_yj(aperture_dir, data_dir),
        "final_reflectance_SPHERE_mean_H.fits": build_sphere_h(aperture_dir, data_dir),
    }
    print(f"Reflectance output directory: {output_dir}")
    for name, data in products.items():
        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError(f"Unexpected output shape for {name}: {data.shape}")
        if not args.check:
            output_dir.mkdir(parents=True, exist_ok=True)
            write_fits_atomic(output_dir / name, data)
        print(f"{'checked' if args.check else 'wrote'} {name}: {data.shape}")


if __name__ == "__main__":
    main()
