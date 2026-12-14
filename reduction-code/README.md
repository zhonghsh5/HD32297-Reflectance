# Instrument reduction scripts

These six scripts are cleaned copies of the production `reduction/run.py` files
in the parent HD32297 project. They perform NMF stellar-PSF subtraction, disk
forward modeling, and MCMC fitting. They are separate from the `photometry/`
scripts that measure the final reduced images.

| Script | Original source | Initial science-cube axes |
| --- | --- | --- |
| `GPI-H.py` | `GPI-H/reduction/run.py` | exposure, wavelength, y, x |
| `GPI-J.py` | `GPI-J/reduction/run.py` | exposure, wavelength, y, x |
| `GPI-K1.py` | `GPI-K1/reduction/run.py` | exposure, wavelength, y, x |
| `GPI-K2.py` | `GPI-K2/reduction/run.py` | exposure, wavelength, y, x |
| `SPHERE-H.py` | `SPHERE-H/reduction/run.py` | wavelength, exposure, y, x |
| `SPHERE-YJ.py` | `SPHERE-YJ/reduction/run.py` | wavelength, exposure, y, x |

Only the production `reduction/` scripts are included. The neighboring
`reduction-DI-*test/` experiments were not copied.

## Cleanup

The copies use English comments and docstrings, consistent formatting, and fewer
imports. Unused helper functions, inactive prior-bound constants, duplicate
SPHERE convolution definitions, and commented-out experiments were removed.
The active numerical expressions, channel selections, masks, fitting parameters,
iteration settings, and data/output file operations are preserved. Module search
paths now select the bundled source trees relative to each script. The original
files were not modified.

## Requirements and input paths

These are the original raw-data workflows, including their restart settings.
The final cubes in `images-use/` are not substitutes for their raw exposures.
Input and output paths are resolved relative to the **process working directory**,
not the location of the copied Python file.

The scripts directly require NumPy, JAX/JAXlib, Astropy, OpenCV, and emcee;
emcee's HDF5 backend also requires h5py. The bundled source trees additionally
import SciPy, Matplotlib, Numba, and image_registration. Use a scientific
environment that supports those versions; the repository's photometry requirements alone do not
specify a complete reduction environment. `SPHERE-YJ.py` also calls `nvidia-smi`
and expects its single-GPU output format.

The external source trees are included at the repository root:

- [`../NMF_imagingJAX-main-negative-data/`](../NMF_imagingJAX-main-negative-data/),
  containing `nmf_imagingJAX.py` and its dependency `NonnegMFJAX.py`.
- [`../DebrisDiskFM-master/`](../DebrisDiskFM-master/), containing the
  `debrisdiskfm` package, original documentation, and license.

Both were copied from the matching local `HD32297-2026-17` scientific project.
The six scripts locate them using `Path(__file__).resolve().parents[1]`, so module
lookup works after moving the repository and does not depend on the working
directory. These are local source snapshots, not fresh upstream downloads.
Python bytecode caches were omitted. Chinese comments in the two NMF modules
were translated to English; their executable code was preserved. All other
copied dependency files are unchanged. See [DEPENDENCIES.md](DEPENDENCIES.md)
for source paths and copy details.

The data paths are:

| Scripts | Required inputs relative to the working directory |
| --- | --- |
| GPI | `../center/`: science cubes, derotated and scale-corrected cubes, angles, wavelengths, satellite-spot positions, image shifts, and stellar-fit parameters |
| GPI H and J | Also `../center/scale_wave_distance.fits` |
| SPHERE H | `../../../2016-12-19-IRDIS/products/`: `science_cube.fits`, `science_derot.fits`, and `wavelength.fits` |
| SPHERE YJ | `../../../2016-12-19-IFS/products/`: `science_cube.fits`, `science_derot.fits`, and `wavelength.fits` |
| Both SPHERE scripts | `../photometry-stellar/save_parameters_all.fits` |

The exact GPI filenames and array slices remain in each instrument script.
Raw inputs and restart products are not included in this folder.

## Running a script

Run the copied script from the matching original reduction workspace, with its
input layout and dependencies available. For example, replacing the two paths
below with your own locations:

```bash
cd /path/to/original-project/GPI-H/reduction
python /path/to/HD32297-Reflectance/reduction-code/GPI-H.py
```

The current `initial_width_disk`, `stop_point`, and loop conditions resume earlier
reductions. Several branches read existing `disk-width-*-components-*.h5` chains
and `flux-*-width-*.fits` files. A fresh empty working directory is therefore not
sufficient even if the raw data are present. Review these settings and prepare
the corresponding restart files before running.

The scripts execute at module level: importing them starts the pipeline too.
Run one instrument in its own working directory because different instruments
use the same output naming patterns.

## Outputs

Outputs are written to the working directory. FITS writes use `overwrite=True`,
and HDF5 chains may be resumed or updated.

- `disk-width-<width>-components-<count>.h5`: emcee chains and sampling state.
- `flux-<count>-width-<width>.fits`: fitted disk-model coefficients by channel.
- `residual-*.fits` and `residual-disk-*.fits`: residual cubes and combined images.
- `model-disk-*.fits`: fitted disk models; additional products depend on the script.

These coefficients and residuals retain the reduction's original normalization;
they are not the final stellar-normalized surface-brightness spectra. Use the
photometry workflow for the products in `reflectance-spectrum/`, whose reflectance
and uncertainty columns are in `arcsec^-2`. See the root [data guide](../ReadMe.md)
for their units and array structure.

## Validation

All six copies and the bundled dependency Python files pass syntax checks
(31 Python files total). All six scripts also pass an import-only check from a
relocated copy of the repository with an unrelated working directory; both
external packages resolve inside that copy. An abstract syntax tree comparison
confirms that numerical code matches the originals after the documented unused
and duplicate statements are removed and module-path setup is accounted for. This is not an end-to-end reduction test:
the raw observations, restart products, and complete scientific environment are
required for that validation.
