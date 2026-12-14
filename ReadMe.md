# HD 32297: disk images, reflectance spectra, and analysis code

This repository contains six reduced GPI/SPHERE image cubes, their calibration
inputs, and 20 reflectance spectra for eight radial apertures. It also includes
photometry scripts, figure notebooks, and the original reduction workflows with
local copies of their NMF and DebrisDiskFM dependencies.

This page describes the repository contents and the **units and array structure
of the released images and spectra**. For photometry and stellar calibration,
see [project-README.md](project-README.md). For raw-data reduction, see
[reduction-code/README.md](reduction-code/README.md).

## Repository contents

| Path | Contents and use |
| --- | --- |
| [images-use/](images-use/) | Six reduced image cubes used for disk photometry |
| [images-use-std/](images-use-std/) | Six matching pixel standard-deviation cubes |
| [wave/](wave/) | Six wavelength arrays; channel selections are listed below |
| [stellar/](stellar/) | Ten stellar-fit parameter files; GPI `-mean` files provide photometry PSF widths and `-all` files provide stellar-flux calibration |
| [photometry/](photometry/) | 44 instrument photometry scripts, eight reflectance generators, and intermediate products |
| [reflectance-spectrum/](reflectance-spectrum/) | 20 calibrated spectra grouped into eight aperture directories |
| [figure-1-image/](figure-1-image/) | Figure 1 notebook, local stellar atmosphere model, and six-panel image PDF |
| [figure-2-reflectance/](figure-2-reflectance/) | Figure 2 notebook and normalized-reflectance PDF/PNG |
| [reduction-code/](reduction-code/) | Six cleaned, English-language NMF and disk-model fitting scripts, one per instrument |
| [NMF_imagingJAX-main-negative-data/](NMF_imagingJAX-main-negative-data/) | Bundled local NMF source snapshot used by the reduction scripts |
| [DebrisDiskFM-master/](DebrisDiskFM-master/) | Bundled local DebrisDiskFM source snapshot, documentation, and original license |

## Choosing a workflow

- **Read the released data:** use the array descriptions and Python example below.
- **Regenerate photometry and reflectance:** follow the
  [photometry quick start](project-README.md#quick-start). These scripts use the
  four shared input directories inside this repository.
- **Recreate Figure 1:** run all cells in
  [figure-1-organized.ipynb](figure-1-image/figure-1-organized.ipynb).
  It uses the local image cubes, wavelengths, stellar fits, and atmosphere model
  to write `figure-1-image/fig-1.pdf` in mJy per square arcsecond.
- **Recreate Figure 2:** run all cells in
  [fig-2.ipynb](figure-2-reflectance/fig-2.ipynb). It reads the 20 local spectra and
  writes `figure-2-reflectance/fig-2.pdf` and `fig-2.png`. Each region is normalized
  at the finite GPI sample nearest 1.637 micrometers and offset vertically for
  display. The displayed normalized curves differ from the stored spectra below.
- **Repeat the original reduction:** follow the
  [reduction instructions](reduction-code/README.md). The six scripts load the
  bundled NMF and DebrisDiskFM source trees relative to their own location.
  Raw observations and restart products are still required; their paths and the
  output paths are relative to the reduction working directory. Importing these
  scripts starts computation, so use them as documented entry scripts.

Start Jupyter from the repository root or the relevant figure folder. Figure 1
requires NumPy, Astropy, and Matplotlib; Figure 2 also requires SciPy. Jupyter is
needed to run the notebooks interactively. The root `requirements.txt` covers
photometry; reduction has additional dependencies described in its own guide.

The bundled source trees were copied from the local `HD32297-2026-17` project.
Their provenance and the comment-only NMF translations are recorded in
[reduction-code/DEPENDENCIES.md](reduction-code/DEPENDENCIES.md).

## Data conventions

All dimensions and indices below follow **NumPy/Astropy order**, with zero-based
indexing. Each file contains one primary FITS HDU with a 64-bit floating-point
array (`BITPIX = -64`). There are no additional image or table extensions.
The headers contain basic array dimensions but no `BUNIT`, wavelength-axis
calibration, or sky-coordinate WCS. The conventions below come from the
photometry code and companion wavelength files.

## `images-use/`: six reduced disk-image cubes

These are reduced images used as input to disk photometry. Each array has shape
`(wavelength channel, y pixel, x pixel)`. For example, `cube[0]` is the first
two-dimensional wavelength plane, and `cube[k, y, x]` is one pixel in channel
`k`. In the FITS header, the same dimensions are listed in reverse order:
`NAXIS1 = x`, `NAXIS2 = y`, and `NAXIS3 = wavelength channel`.

| File | NumPy shape | Pixel scale used by the code | Wavelength coverage (micrometers) |
| --- | --- | --- | --- |
| `GPI-J.fits` | `(37, 257, 257)` | 0.01414 arcsec/pixel | 1.114073–1.349727 |
| `GPI-H.fits` | `(37, 257, 257)` | 0.01414 arcsec/pixel | 1.494605–1.797395 |
| `GPI-K1.fits` | `(26, 257, 257)` | 0.01414 arcsec/pixel | 1.929011–2.143605 |
| `GPI-K2.fits` | `(31, 257, 257)` | 0.01414 arcsec/pixel | 2.115441–2.356251 |
| `SPHERE-H.fits` | `(2, 320, 320)` | 0.01225 arcsec/pixel | Both planes: 1.625 |
| `SPHERE-YJ.fits` | `(34, 276, 276)` | 0.00746 arcsec/pixel | 0.970770–1.319550 |

### Image values and units

Pixel values retain the numerical signal scale of the original reduction.
**The exact detector unit (for example, ADU, electrons, or a count rate) is not
specified in these FITS headers and is not established by the local photometry
scripts.** Treat them as native instrumental signal values per image pixel.
They have not been converted by this photometry workflow to Jy, Jy/arcsec², or
stellar-normalized reflectance.

The photometry scripts apply masks and PSF matching, measure mean pixel signal,
and subsequently use stellar calibration and pixel area to obtain reflectance.
Pixel scales in the table are code settings, not WCS metadata in the images.
The code assumes the geometric image center at
`((nx - 1) / 2, (ny - 1) / 2)` in zero-based pixel coordinates.

NaN values mark unavailable pixels. Finite negative values can occur in reduced
images and are not automatically missing data. The files do not establish
north/east orientation through their headers. GPI photometry flips each image
plane left-to-right before applying its photometry masks; the stored cubes are
the inputs before that operation.

### Wavelength mapping

Wavelengths are stored separately under `wave/`. The image cubes already have
the selected channel counts shown above: **apply these selections to the
wavelength arrays, not again to the image cubes**.

| Image cube | Matching wavelength array in micrometers |
| --- | --- |
| `GPI-J.fits` | `fits.getdata("wave/GPI-J.fits")` |
| `GPI-H.fits` | `fits.getdata("wave/GPI-H.fits")` |
| `GPI-K1.fits` | `fits.getdata("wave/GPI-K1.fits")[5:-6]` |
| `GPI-K2.fits` | `fits.getdata("wave/GPI-K2.fits")[1:-5]` |
| `SPHERE-H.fits` | `fits.getdata("wave/SPHERE-H.fits") / 1000.0` |
| `SPHERE-YJ.fits` | `np.delete(fits.getdata("wave/SPHERE-YJ.fits")[2:-2], -2) / 1000.0` |

The GPI wavelength files use micrometers. The SPHERE wavelength files use
nanometers, so division by 1000 gives micrometers. For SPHERE-YJ, remove the
penultimate channel **after** the `[2:-2]` selection.

Uncertainty maps are separate files named
`images-use-std/<instrument>-std.fits`. They have the same shape and signal
units as the corresponding image cube and contain standard deviations;
the photometry scripts square them to obtain variances.

## `reflectance-spectrum/`: 20 calibrated spectrum files

There are eight aperture subdirectories. Directories 0.4–0.7 each contain three
FITS files (GPI, SPHERE-YJ, SPHERE-H). Directories 0.8–1.1 each contain two
(GPI and SPHERE-H), with no SPHERE-YJ product:

```text
reflectance-spectrum/
├── photometry-disk-0.4/
│   ├── final_reflectance_GPI_mean.fits
│   ├── final_reflectance_SPHERE_mean.fits
│   └── final_reflectance_SPHERE_mean_H.fits
├── photometry-disk-0.5/  # Same three filenames
├── photometry-disk-0.6/
├── photometry-disk-0.7/
├── photometry-disk-0.8/  # GPI and SPHERE-H only
├── photometry-disk-0.9/
├── photometry-disk-1.0/
└── photometry-disk-1.1/
```

These are primary-HDU **two-dimensional image arrays**, not FITS binary tables.
Read them with `fits.getdata(path)` and select columns by numerical index.

| Filename | NumPy shape | Contents |
| --- | --- | --- |
| `final_reflectance_GPI_mean.fits` | `(134, 3)` | J, H, K1, K2 spectra concatenated, with three NaN separator rows |
| `final_reflectance_SPHERE_mean.fits` | `(34, 3)` | SPHERE-YJ spectrum; only in directories 0.4–0.7 |
| `final_reflectance_SPHERE_mean_H.fits` | `(1, 3)` | One SPHERE-H measurement combining its two image planes |

### Column definitions and units

| Column index | Quantity | Unit |
| --- | --- | --- |
| 0 | Wavelength | Micrometers (`um`) |
| 1 | Stellar-normalized disk surface brightness, called reflectance here | `arcsec^-2` |
| 2 | Propagated absolute uncertainty on column 1 | `arcsec^-2` |

The stored reflectance is calculated as

```text
R = mean disk signal per pixel / calibrated stellar flux / pixel area
pixel area = (pixel scale in arcsec/pixel)^2
```

It describes disk brightness relative to the star per square arcsecond. It is
not a dimensionless albedo or an absolute flux density in Jy. The code divides
by the squared pixel scale in milliarcseconds and multiplies by `1e6`, which
produces the `arcsec^-2` convention above. Do not apply that conversion again
when reading the saved spectra.

The generator averages disk directions at indices 0 and 2. Its uncertainty
combines the propagated pixel-noise term from disk photometry with the
stellar-flux uncertainty in quadrature. The separately measured background
aperture scatter in the disk-flux arrays is not the disk-error term used here.
Column 2 is an absolute error, not a variance or fractional error; no covariance
matrix is included. SPHERE-H additionally combines its two wavelength planes,
giving one point at 1.625 micrometers.

### GPI band boundaries

| Band or separator | Zero-based row indices | NumPy slice |
| --- | --- | --- |
| J | 0–36 | `[0:37]` |
| Separator | 37 | `[37]` |
| H | 38–74 | `[38:75]` |
| Separator | 75 | `[75]` |
| K1 | 76–101 | `[76:102]` |
| Separator | 102 | `[102]` |
| K2 | 103–133 | `[103:134]` |

All three columns are NaN in a separator row. These rows are deliberate gaps,
not failed measurements. Keep them when plotting separate band segments, or
filter them out when numerical calculations require only finite samples.

### Apertures represented by the spectra

The directory suffix identifies an aperture configuration. The actual inner
and outer bounds, in arcseconds, are:

| Directory | GPI and SPHERE-H | SPHERE-YJ |
| --- | --- | --- |
| `photometry-disk-0.4` | 0.4–0.5 | 0.4–0.5 |
| `photometry-disk-0.5` | 0.5–0.6 | 0.5–0.6 |
| `photometry-disk-0.6` | 0.6–0.7 | 0.6–0.7 |
| `photometry-disk-0.7` | 0.7–0.8 | 0.7–0.8 |
| `photometry-disk-0.8` | 0.8–0.9 | Not included |
| `photometry-disk-0.9` | 0.9–1.0 | Not included |
| `photometry-disk-1.0` | 1.0–1.1 | Not included |
| `photometry-disk-1.1` | 1.1–1.2 | Not included |

Directories 0.8–1.1 contain no SPHERE-YJ reflectance spectra, disk-flux
measurements, or aperture masks. Their generators do not read SPHERE-YJ data.
The shared SPHERE-YJ cube and calibration inputs remain available for 0.4–0.7.
Image cubes in `images-use/` do not themselves select an aperture.

## Reading the data

Run this example from the repository root `HD32297-Reflectance/`, or set
`root` to its absolute path. It reads existing files without changing them.

```python
from pathlib import Path
import numpy as np
from astropy.io import fits

root = Path(".")
cube = fits.getdata(root / "images-use/GPI-K1.fits")
wavelength_um = fits.getdata(root / "wave/GPI-K1.fits")[5:-6]
assert cube.shape[0] == len(wavelength_um)
first_image = cube[0]  # Shape (257, 257); native instrumental signal values.

spectrum = fits.getdata(
    root / "reflectance-spectrum/photometry-disk-0.4/"
    "final_reflectance_GPI_mean.fits"
)
finite_rows = np.isfinite(spectrum).all(axis=1)
wavelength_um, reflectance, uncertainty = spectrum[finite_rows].T
# Units: micrometers, arcsec^-2, arcsec^-2. There are 131 finite GPI rows.
```
