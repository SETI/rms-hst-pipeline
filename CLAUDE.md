# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Required environment variables

`HST_STAGING`, `HST_PIPELINE`, and `HST_BUNDLES` are read at import time in
`hst_helper/__init__.py` — no defaults. If any is unset or empty, importing any pipeline
module raises `hst_helper.MissingEnvironmentError` (a `RuntimeError`) naming every missing
variable, and pytest collection fails the same way. `import hst_pipeline` on its own does
not read them.

- `HST_STAGING` — where MAST downloads land
- `HST_PIPELINE` — logs, program info, `task_queue.db`
- `HST_BUNDLES` — final deliverable bundles

(`PDS_HST_PIPELINE` is no longer used. The task queue dispatches console scripts by name
rather than locating `.py` files inside the checkout.)

## Setup

```bash
./scripts/setup-venv.sh && source venv/bin/activate
pip install --no-deps -e ../rms-hst-targets
```

Or `pip install -e ".[dev]"` for the first line. `rms-hst-targets` isn't on PyPI, so
`pyproject.toml` names it by GitHub URL, but its committed caches need a source checkout;
the second line swaps the GitHub copy for an editable clone beside this checkout. It must
be `--no-deps`, since pip otherwise reports a conflict with the URL, and it must be
repeated after any rerun of the first line, which reinstalls the GitHub copy.
`rms-picmaker` (2.3.0 or later) and `rms-psiops` come from PyPI. Dependencies live in `pyproject.toml`; there is no
requirements lockfile. Installing puts the ten task commands (`hst-pipeline`,
`hst-query-products`, …) on `PATH`; they are declared in `[project.scripts]` and are what
`queue_manager/config.py`'s `TASK_INFO` dispatches. `hst-dedupe-staging` is also declared
there but is a one-time maintenance command, not a task. Finalizing also needs the PDS4
`validate` tool on `PATH` and `JAVA_HOME` set.

## Tests

```bash
pytest -m "not network"       # the fast, deterministic suite — default when iterating
pytest                        # everything, including the MAST tests
./scripts/run-all-checks.sh   # what CI enforces
```

`pythonpath = ["src"]` in `pyproject.toml` means the tests import the package without an
install, and they run from the repo root — no directory-dependent invocation any more.

Don't run the `network` tests unless asked. They query MAST live and assert exact result
counts (which drift), `test_retrieve_hst_visit.py` downloads 135 files, and
`test_pipeline_run.py` takes ~3 minutes and **deletes** the `HST_PIPELINE`/`HST_BUNDLES`
directories for proposal 16167 in `setup_method`. A network-dependent count assertion
failing is usually MAST drifting, not a regression.

Tests write into a parallel `_testing` tree (`get_program_dir_path(..., testing=True)` →
`hst_07885_testing`) so real data is untouched. Label tests write `.lblx` into
`tests/golden_copies/` and clean up in teardown.

`src/hst_pipeline/citation_tests/` holds standalone scripts, not pytest, and depends on
local data that isn't in the repo.

Tests marked `targets_data` exercise real target identification and need the committed
caches in a source checkout of `rms-hst-targets`; they are deselected in CI alongside
`network`.

## Code style

CI follows rms-oops. `.github/workflows/run-lint.yml` enforces ruff (the linter of
record, `ruff check .`), flake8 (only the E12/E13 continuation-line checks, which ruff
lacks), mypy (on `tests/` only, since `src/` has no annotations), pyroma `--min=10`,
bandit on `src/`, vulture on `src/`, PyMarkdown, and the docs build
(`sphinx -W -n -E`). `run-tests.yml` runs the tests. Their configuration is in
`pyproject.toml` and `.flake8`, and `./scripts/run-all-checks.sh` runs the same checks
locally. A bandit finding that is a false positive gets `# nosec <id>` on its line, with
the reason in a comment of its own above it; bandit reads any words after `nosec` as
test IDs. No formatter is used: `ruff format` would undo the column alignment. Match the
surrounding code:

- 90-column `####...` banner comment at the top of each module, with the module path and a one-line description
- Single quotes for string literals; double quotes for docstrings or strings containing apostrophes
- Docstrings use aligned `Input:` / `Returns:` blocks, not Google or NumPy style
- Soft ~90-character wrap; parenthesized, vertically aligned multi-line imports

## Layout and conventions

`src/hst_pipeline/` is the package. `pipeline/` holds thin CLI entry points, each with a
`main(argv=None)` bound to a console script, that delegate to same-named top-level modules
in the package. `queue_manager/` is a SQLite/SQLAlchemy task queue whose task order,
priorities, and command names all live in `queue_manager/config.py`.

All imports within the package are absolute and `hst_pipeline.`-qualified.

Data directories follow `<root>/hst_<nnnnn>/visit_<ss>/` — proposal ID zero-padded to 5
digits, visit 2 chars. IDs are accepted padded or unpadded (`7885` and `07885`) and
normalized internally, so don't compare them as strings when building paths. Superseded
files move to `backups/` with a `-<ymdhms>` suffix.

Each file is stored once in staging. `hst-retrieve-visit` downloads into
`<HST_STAGING>/hst_<nnnnn>/visit_<ss>/mastDownload/`, which is only an inbox;
`hst-prepare-browse` then moves every file into its collection directory,
`<HST_STAGING>/hst_<nnnnn>/<collection>/visit_<ss>/`, and `hst-label-products` labels
the files there. Run them in that order.

Every request to MAST (a query, a product list, or one file's download) is retried up to
`RETRY` (5) times, waiting `query_utils.RETRY_WAITS` between attempts, when it fails in a
way a later attempt may not repeat (`query_utils.with_retries`; astroquery and requests
raise their own error classes, not the built-in `ConnectionError`/`TimeoutError`). Files
are downloaded by `query_utils.download_mast_file`, not astroquery's
`Observations.download_file`, which has no timeout; a server silent for
`DOWNLOAD_TIMEOUT` raises. astroquery sends its queries and product lists without a
timeout too, so `query_utils` mounts a `TimeoutHTTPAdapter` on its session
(`Observations._session`) that gives each such request `QUERY_TIMEOUT`; a MAST query once
hung for hours. A file that isn't the size MAST lists is retried, but MAST
sometimes lists the wrong size (in 13609 and 13633, a trl file one FITS block longer or
shorter): on the last attempt, a `.fits` file the same size on every attempt and a whole
number of 2880-byte FITS blocks is kept, with a WARNING
(`query_utils.unlisted_size_to_accept`). Each file is written as `.part`, then renamed to its
`tmp_`-prefixed name, and the `tmp_` prefix is dropped only once the whole visit is
downloaded. A failed `hst-retrieve-visit` keeps its complete `tmp_` files, so its retry
downloads only the missing ones and those not the size MAST lists; `hst-prepare-browse`
leaves `tmp_` and `.part` files in the inbox.

A rerun redoes only the visits that `hst-query-products` finds changed: those whose
MAST file list or TRL checksums differ from the visit's `products.txt` and
`trl_checksums.txt` in `<HST_PIPELINE>/hst_<nnnnn>/visit_<ss>/`. It writes the new lists
as `*.pending`; `hst-label-products` commits them once it has labeled the visit
(`fs_utils.commit_visit_lists`), and a failed `hst-retrieve-visit` discards them, so an
unfinished visit is found changed again. `hst-get-program-info` gives every proposal file
one download replaces the same `-<ymdhms>` in `backups/`; the document's minor version
is the number of such times (`finalize_document.count_document_revisions`). So a file is
replaced only by a download whose bytes differ and that is the file it should be
(`get_program_info.proposal_file_problem`): a `.pdf` must start with `%PDF`, and the
others must not be HTML pages. MAST sometimes returns an error page ("Can't connect to
MASTOPSDB1") with HTTP status 200 in place of the `<nnnnn>.html` proposal page; it is
retried, and neither it nor an empty page replaces a saved page
(`get_program_info.mast_page_kind`). If MAST keeps failing and no page is saved, the task
fails (`ProposalPageError`) rather than citing the observation records.

`hst-label-products --visit` compares each product with its previous version in the
program's bundle (`--old` overrides). A label whose FITS file is identical and whose
content is unchanged, apart from version numbers and `Modification_History`
(`product_labels.label_bodies_match`), is kept as it was; otherwise the version becomes
x.(n+1) for a changed label or (x+1).0 for a changed FITS file. Finalize lists each
product in its collection inventory at the version in its label, and browse labels cite
their data product's version. Collection and bundle versions are still always 1.0.

Every image product gets a picmaker preview: `hst-prepare-browse` runs picmaker, always
with `PICMAKER_BROWSE_OPTIONS` (`mosaic=True, footprint=7, percentiles=(0.01, 99.99),
mask_ranges=(0, 0)`), on each FITS file lacking a preview whose suffix is listed for its
instrument in `suffix_info.PICMAKER_BROWSE_SUFFIXES` (ACS, COS imaging, FOC, NICMOS, STIS
imaging, WFC3, WFPC, WFPC2) and that holds an image array. COS and STIS files qualify only
with `OBSTYPE = IMAGING` (`PICMAKER_BROWSE_REQUIREMENTS`), e.g., target acquisitions;
their labels likewise call those arrays `Array_2D_Image`, and all other COS/STIS arrays
`Array_2D_Spectrum` (`hdu_dictionary_support.science_array_class_suffix`). FOS arrays are
spectra too, except those taken through its camera mirror (`FGWA_ID = CAM`, mostly target
acquisitions), which are images. A multi-group FOS raw file (`d0f`/`q0f`) is a 3-D array
whose axes are `Readout, Y-Step, Pixel` (`ARRAY_3D_AXIS_NAMES`); other 3-D arrays, such as
the WFPC2 detector stack, are `Detector, Line, Sample`. A unit axis is dropped, so an FOS
file with one Y-step per readout is 2-D. FOC raw images
(`d0f`) and WFPC and WFPC2 images (`c0f`/`d0f`, `c0m`/`d0m`) are also passed `dq_dir`, the
visit directory of their data quality collection (`suffix_info.HST_DQ_SUFFIXES`), since
picmaker otherwise looks for the DQ file beside the image; flagged pixels are left out of
the stretch but drawn normally (picmaker blacks them out only with `desnow`, which isn't
passed). FGS and HSP science products, for which MAST has no previews, are plotted as
PNGs by `hst-prepare-browse` with the plotters in `browse/` (`fgs_browse` for the FGS
a1f-a3f time series, `hsp_browse` for the HSP c0f-c3f and d0f-d3f photometry;
`suffix_info.PLOT_BROWSE_SUFFIXES`), in the parallel `browse_<inst>_<suffix>`
collection; a file that can't be plotted is logged as an error and gets no plot. HSP
data are plotted against time (`CTYPE1 = TIME`, `CD1_1` seconds per sample), every
sample unaveraged, raw counts and DN as a rate per second; a y-axis is never written as
an offset and is at least `HSP_MIN_RELATIVE_RANGE` of its values wide, so a constant
series is flat. The 20×20 HSP d0f area
scans (74 files, in 14 programs) are images, which `hsp_browse` refuses.
An HSP star-sky observation (all the 1-D HSP files) records star and sky at once with
two detectors, yet its `EXPTIME` is twice the samples times `SAMPTIME` and its `EXPEND`
is that much late; its labels' `exposure_duration` and stop time use the samples times
`SAMPTIME` instead (`get_time_coordinates.hsp_exposure_time`). The area scans' `EXPTIME`
is right. Other
non-image products, those of FOS and GHRS and the COS and STIS spectra
(`MAST_SPECTRUM_BROWSE_SUFFIXES`), keep MAST's JPEG/PNG previews, filed under their MAST
names; no other MAST preview is downloaded. This needs
`rms-picmaker` 2.3.0 or later; earlier releases can't read WFPC2 files or take
`mask_ranges` or `dq_dir`.
picmaker masks ACS, COS, NICMOS, STIS, and WFC3 images with the `DQ` extension of the same
file, and FOC `d0f`, WFPC, and WFPC2 images with their separate DQ files. FOC's calibrated
`c0f` images have no DQ file and aren't masked (FOC's `c1f` is an image, not a DQ file).
The `footprint` median filter, from `rms-psiops`, leaves masked pixels out of each median.
For NICMOS, picmaker leaves unmasked the pixels whose only DQ flags are 16 (grot), 64
(saturated), 1024 (source), or 2048 (signal in the 0th read), in every NICMOS file type.

Only moving-target observations (MAST's `mtFlag`) are retrieved, except that for a given
proposal `query_mast_slice` also keeps every FGS and HSP observation
(`query_utils.NON_MOVING_INSTRUMENTS`), since MAST never flags those targets as moving.
Broad queries without a proposal ID still ask MAST for moving targets only.
Programs that test the telescope (orbital verification, calibration, science
verification, servicing mission orbital verification, and engineering; MAST
`proposal_type` `OV`, `CAL`, `SV`, `SMOV`, `ENG`, or `SM<x>`, which is how MAST names the
servicing mission programs) are a special case. MAST flags some of their targets as
moving that aren't solar system bodies, such as the anti-Sun pointings of 01478, while
others observe planets, such as Saturn in 11055. `query_mast_slice` keeps their
observations only if MAST's `target_classification` names a solar system target
(`query_utils.is_rejected_test_row`): "PLANET; SATURN" is kept, but "CALIBRATION;ANTISUN"
or "OTHER; SLEW WHILE EXPOSING" is not. Science programs aren't filtered this way,
because many genuine ones have targets MAST classifies as "STAR" or "CALIBRATION" (the
occulted stars and astrometric reference stars of FGS and HSP programs) or as "OFFSET;
URANUS". Only observations whose `target_classification` names an extragalactic object
("GALAXY", "QSO", ...; `query_utils.is_extragalactic_row`) are dropped from every program:
MAST flags the quasar 3C 47 in the FOS program 03858 as moving. A proposal left with no
observations is skipped: `hst-query-products` finds no visits and `hst-retrieve-visit`
downloads nothing.

`hst-get-program-info` downloads the Phase 2 files (.apt, .pdf, .pro, .prop) from
STScI, and the citation info comes from the .apt or else the .pro file. Early programs
(roughly Cycles 0–3) have neither, so it falls back to the MAST proposal search page,
saved as `<nnnnn>.html` in the pipeline directory and parsed by
`citations/citation_information_from_mast.py`. That page names only the PI and gives no
year, so the citation has one author and the publication year is the end of the cycle
(`citations.YEARS_FOR_CYCLE`; Cycle 0, MAST's name for programs before Cycle 1, ends in
1991). Citations and the bundle title cite a program as "HST Cycle 7 Program 7885", or
as "HST Program 4886" when its title already names its cycle ("CO on Mars - Cycle 3 -
High"), so the cycle isn't repeated (`Citation_Information.program_designation`). A
title naming more than one cycle ("... Cycle 3 - High, Carryover to Cycle 4", "Cycles 25
& 26") counts as naming none (`citations.cycles.cycles_in_title`), so the cycle is
always cited, even if that repeats it.
`finalize_document.get_document_files` puts the proposal files, or failing those the
`<nnnnn>.html` page, in the bundle's `document/` collection; the page is copied
without the MAST site's header and footer, so it begins with `<hr>` and the title. Its
URL and retrieval date go in an `External_Reference` in the document label. If that page is
empty too (MAST has no proposal information, e.g., 03064 or 04113), the citation comes
from MAST's observation records of the program (`obs_title`, `proposal_pi`,
`proposal_type`), summarized in `<nnnnn>-mast-observations.json` in the pipeline
directory, which isn't delivered (`citation_information_from_mast.
citation_information_from_observations`). A scheduling priority ending the title (" -
HIGH") is dropped. The cycle is the one the title names, or Cycle 0 if every observation
ended before Cycle 1 began (1 July 1991); otherwise there's no citation, unless
`citation_information_from_mast.CYCLE_OVERRIDES` gives the cycle by hand (2957, a Cycle 1
DD program; neighboring program numbers don't settle the cycle in this era). Such a program
has no document of its own, so its document collection holds only the handbooks, and its
investigation's description says no abstract is available. The citation is read from
these files whenever it's needed (`general_utils.get_citation_info`); it isn't saved
anywhere else.

`HST_HANDBOOKS` names the HST handbooks bundle (e.g., `/Volumes/Data-SSD/HST_HANDBOOKS`;
veraPDF in `validate` can't open paths with spaces).
It is read only when the document collection is built, not at import, and
`finalize_document.get_handbooks_dir()` raises `HandbooksError` if it is missing. A
handbook in that bundle's `document/` directory goes with every instrument named by a
`<keyword>` in its label's `Citation_Information` (case is ignored; `WFPC` is WF/PC and
`WFPC2` is WFPC2), so a volume of the HST Data Handbook that covers several instruments
lists each of them. For each of the program's instruments, every such `Product_Document`
label and the documents its `file_name`s name are copied into the program's `document/`
collection; file names don't matter, except that every handbook file's name has a dash,
which is how stale copies are recognized. The LIDs of the copied labels are listed in
`collection.csv` as secondary members (`S,<lid>`, no VID). Every member of the context collection
(`collection_context.csv`) is likewise secondary and listed by LID alone, so it means the
latest registered version: the instruments, the instrument host, the investigation, and
the targets, even a target label written into the bundle for a target PDS hasn't
registered (`create_target_label`), since its LID puts its primary collection in PDS's
own `urn:nasa:pds:context`. As in PDS's context bundle, each context product label in
`context/` is in a subdirectory named for the type in its LID and is named for the rest
of its LID and its version: `context/investigation/individual.hst_<nnnnn>_1.0.lblx`,
`context/target/comet.2i_borisov_1.0.lblx` (`finalize_context`). The transfer manifest
lists them by those LIDVIDs. Finalizing removes the context product labels of an
earlier finalize, including those of the old flat layout, before writing them again. Handbooks no longer selected
are removed on the next finalize. The tests pass `handbooks_dir` explicitly, using
`tests/utils.make_handbooks_dir()`. The bundle, data collection, and product labels refer
to each instrument's two handbooks by LID (`hst_helper.HANDBOOK_LID`, e.g.,
`urn:nasa:pds:hst_handbooks:document:wfpc-data-handbook`); the templates spell that
pattern out, and finalizing warns if a handbook it names is missing from `HST_HANDBOOKS`.

Labels use PDS4 Information Model 1.26.0.0 (`PDS4_PDS_1Q00`), the HST dictionary
`PDS4_HST_1M00_1200` (1.2.0.0, its latest release, built on IM 1.22), and the Display
dictionary `PDS4_DISP_1Q00_1510`. HST 1.2.0.0 makes `exposure_type` nillable, so that
a blank `EXPFLAG` (in the FGS dmf files of 04669, 05641, 06258, 06272, and 06273) can
make it nil with `nilReason="missing"` (a missing one is `INDETERMINATE`), and it allows
a `gyroscope_mode` of 1, since `GYROMODE` is labeled as given (11497's 2008 WFPC2 files,
and most programs since HST went to one gyroscope in mid-2024); 1.1.0.0 accepted
neither. The version appears in every template, in
`hst_helper` (`INFORMATION_MODEL_VERSION` and the schema collection's `*_LIDVID`s), in
`xml/`, and in `validate-pdart`; change them together. Reference types follow the product class:
`Product_Ancillary` labels use `ancillary_to_*`, and observational products refer to
ancillary ones with `data_to_ancillary_data` and to partially processed ones with
`data_to_partially_processed_product` (`DATA_REF_TYPES` in `PRODUCT_LABEL.lblx`).
An association with a combined product of its own (drz, mos, x1dsum, ...; see
`product_labels.association_product_dicts`) takes its metadata and time range from that
product's header, not from its exposures, and the product refers to the association's
own asn, jif, jit, spt, and trl files. Two exceptions: when `ROOTNAME` names an exposure
(COS x1dsum), `mast_observation_id` is `ASN_ID`; and an ACS/WFC or WFC3/UVIS drz, whose
`CCDCHIP` is -999, takes its chips from the exposures. A COS/FUV spectrum's detectors
are the segments its table's rows name; an exposure that recorded nothing (`EXPFLAG = NO
DATA`, e.g., 15848's le2o03010) has a table without rows, so its primary header's
`SEGMENT` names them instead, or, if it has none (16211's ledm06010), the exposures it
combines (`product_labels.needs_source_detector_ids`).

Under `HST_BUNDLES` only the program directory has a suffix:
`<HST_BUNDLES>/hst_<nnnnn>-deliverable/` holds the manifests and `validation-report.txt`,
and the bundle itself is `<HST_BUNDLES>/hst_<nnnnn>-deliverable/hst_<nnnnn>/`
(`get_program_dir_path(..., 'bundles')` and `get_deliverable_path()` respectively).

Every label the pipeline writes, and every template in `templates/`, ends in `.lblx`,
not `.xml` (`suffix_info.LABEL_SUFFIX`, re-exported by `hst_helper`); `validate-pdart`
passes `-e lblx` so that validate looks for them. `xml/` keeps its `.xml`, `.xsd`, and
`.sch` schema files.

`templates/` and `xml/` are package data resolved relative to
`__file__`, and are declared in `[tool.setuptools.package-data]`. Anything added there
needs a matching entry or it won't ship in the wheel.

Target identification lives in the separate `rms-hst-targets` package (imported as
`targets`). `target_support.py` is a thin adapter that keeps the old
`hst_target_identifications()` contract over it, so the label-building code above it is
unchanged. That adapter is the only place allowed to touch `targets` internals.
It leaves out the alternate titles that aren't ASCII, since PDS4 requires an
`alternate_designation` to be basic Latin; `rms-hst-targets` also spells such a name in
ASCII (469705 ǂKá̦gára is also "469705 qcKagara").
A target that can't be identified stops labeling: `hst-label-products` logs every
failure in the visit, writes none of its labels, and exits with an error
(`product_labels.UnidentifiedTargetError`), so the visit stays uncommitted and the program
is never finalized with a target it can't name. The fix is an entry in `rms-hst-targets`'
`_HST_PROGRAM_OVERRIDES` (e.g., the occulted star and occulting body of an HSP
occultation), or excluding the program at the query if it isn't planetary. An
identification copied from a previous label is used only if none of its targets is a
placeholder (`UNK` or an empty LID). A parallel exposure (`TARGNAME` `ANY`, e.g., the
ACS/WFC images taken alongside HRC images of a KBO) whose target can't be identified
takes the targets of an exposure in the same visit with the same `TARG_ID` and `MT_LV1_*`
keywords (`product_labels.parallel_target_identifications`). A wavelength calibration
lamp exposure (`TARGNAME` `WAVE`, e.g., 17780's lfee01fgq), which observes no target,
takes the targets of its visit's other exposures if they all have the same ones
(`product_labels.calibration_target_identifications`).

Every task's entry point opens its logger with `hst_helper.log_support.setup_task_logger`
and closes it with `close_task_logger`. Besides the timestamped log, the logger appends
WARNING and worse to `<HST_PIPELINE>/hst_<nnnnn>/WARNINGS.log` (or
`<HST_PIPELINE>/logs/WARNINGS.log` for tasks that belong to no program). Closing a run
with any warning adds a line to `<HST_PIPELINE>/NEEDS_REVIEW.log`. The queue manager adds
lines there too, for tasks that exit nonzero or that it kills. So reserve WARNING for
what someone should look at, and log routine repairs at INFO. `run_validation` logs each
message in validate's report, except that `warning.product_not_registered` goes to INFO.

`run_validation.py` shells out to `validate-pdart`, which needs the PDS4 `validate` tool on
`PATH` and reads schemas from the package's own `xml/` directory. That tool's exit status
doesn't say whether the bundle passed (5.0 exits 1 both for failures and when it doesn't
finish), hence the `FAIL` grep in the wrapper. A `validation-report.txt` means the bundle
was validated, so it's always complete: validate writes `validation-report.txt.part`,
which the wrapper renames only if it ends with `End of Report`, and finalizing first
moves the previous report to the deliverable directory's `backups/`
(`run_validation.backup_validation_report`), so a finalize that doesn't finish leaves no
report and is redone. `run_validation` returns the number of
errors in the report (at least 1 if the wrapper failed), and `hst-finalize-bundle` exits
with status 1 when it isn't 0, leaving the bundle in place and still removing its task
from the queue.

`hst_helper/__init__.py` has several hardcoded placeholders marked `TODO` —
`DOI = '10.1/2'`, a `VID_DICT` that always returns 1.0. Treat them as known gaps, not as
values to trust. MAST queries are limited to data released between `START_DATE` and
`END_DATE`. `END_DATE` is `(2100, 1, 1)`, excluding no released data, unless the optional
`HST_END_DATE` environment variable (`YYYY-MM-DD`) overrides it. `tests/conftest.py`
sets `HST_END_DATE=2025-01-01` (unless it's already set) so the MAST counts the network
tests assert stay fixed; the pipeline subprocesses those tests start inherit it.

## archive/

Frozen. Don't edit it, don't include it in refactors, and don't use it as a style
reference — it follows the old PDART project's black/mypy conventions, which don't apply
to `src/`.

## Contributing

All changes go through GitHub pull requests. Code changes must come with new or updated
tests, and docstrings must be kept current. Issues are labeled `A-Bug` or `A-Enhancement`.
