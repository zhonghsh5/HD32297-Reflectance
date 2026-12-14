# Bundled dependency provenance

These source snapshots support the six instrument reduction scripts. They were
copied on 2026-12-14 from the existing local scientific project, preserving its
NMF implementation for data that may contain negative values.

| Repository folder | Local source | Files copied |
| --- | --- | --- |
| `NMF_imagingJAX-main-negative-data/` | `/media/zhong/data1/HD32297/HD32297-2026-17/NMF_imagingJAX-main-negative-data/` | 8 |
| `DebrisDiskFM-master/` | `/media/zhong/data1/HD32297/HD32297-2026-17/DebrisDiskFM-master/` | 26 |

The paths in this table record provenance only; the scripts do not use them.
No Git metadata or Python bytecode caches were copied. Documentation, examples,
and the DebrisDiskFM license were retained. The local NMF source tree contains
no separate license file; none was added or inferred.

Only Chinese comments in `nmf_imagingJAX.py` and `NonnegMFJAX.py` were translated.
Their abstract syntax trees are identical to the source files. All other copied
files are byte-for-byte identical to their local sources.

The examples shipped with these dependencies retain their original data paths.
They are included as upstream material; they are not the six cleaned HD32297
entry scripts in this folder. These snapshots still need their Python package
dependencies installed in the active environment.
