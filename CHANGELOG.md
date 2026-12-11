# Change Log
All notable changes to this project will be documented in this file.

## Unreleased

### Added

### Changed

## [2.2.0] = 2026-12-11

### Added
- `EphysDataSet.sweep_numbers` property to get the sweep numbers without building the sweep table #624
- `run_feature_vector_extraction_flex` script for feature vector extraction from sweeps with
  differing start and end times, including transient removal #592
- Support for Python 3.15 #600

### Changed
- Rework sweep categorization and QC options, update the RMS QC and use averaged test pulses
  with curve fitting for the voltage-clamp QC features #592
- Regenerate the stimulus ontology from LIMS and add missing codes #592
- Speed up `find_time_index`, peak detection in `get_stim_characteristics` and cache the Bessel
  filter design #592
- Removed Python 3.10 support #600
- Removed the `x_to_nwb` module and the `run_x_to_nwb_conversion` and `nwb_to_pdf` scripts #610
- Move to dependency groups and prefer uv with its lockfile #612
- Add linting with prek and ruff #611 #619
- Drop the upper bound for numpydoc #621
- Run tests in parallel with pytest-xdist #620
- Deprecate `load_into_memory`, NWB files are now always read from disk to reduce memory usage #626

### Fixed
- Guard against all-NaN tau in `analyze_subthreshold` #592
- Fix the readthedocs build and docstrings rendering with sphinx warnings #605 #617
- Save QC figures with Pillow instead of the removed `scipy.misc` #623
- Fix pandas and marshmallow deprecation warnings #623
- Fix the `pause` and `burst` spike train features raising `AttributeError` #625

## [2.1.2] = 2025-12-10

Fixed:
- Fix the tag filter of the release CI, as it does not support the regex anchor ^ #591

## [2.1.1] = 2025-12-10

Fixed:
- Fix the tag selection of the release CI #589

## [2.1.0] = 2025-12-10

Changed:
- Removed Python 3.9 support #587
- Add testing with Python 3.14
- Move release CI to github actions and drop circle CI #584

Fixed:
- Convert more large files to git LFS #570
- Move to pyproject.toml packaging using hatch #571
- Fix and silence warnings #578
- Require fixed pynwb version 3.1.2 #580
- Get on-premise tests working again #581
- Get the tests working again with newer version of dependencies, remove dependency on AllenSDK #582

## [2.0.0] = 2024-10-23
Changed:
- Removed Python 3.6 support
- Updated dependencies and library for Python 3.9 to 3.11 support
- Moved CI and testing to GitHub Actions

## [1.0.8] = 2023-06-29
Changed:
- Fixed an error that was obscuring underlying errors when trying to _get_series information for a PatchClampSeries

## [1.0.7] = 2022-12-5
Changed:
- Added StimulusType and STIMULUS_TYPE_NAME_MAPPING to stimulus ontology, replacing definitions in EphysDataset
- Updated data_set_features to use correct sweep feature extractor detection parameters based on StimulusType

## [1.0.6] = 2022-6-29
Changed:
- Stop IPFX from caching its NWB Schemas when writing/modifying NWB files

## [1.0.5] = 2021-12-13
Bug fixes:
- Converts nwb_version attribute to string if it is in utf-8 encoded bytes.

## [1.0.4] = 2021-07-29
Changed:
- selects recording rather than sweep epoch by default
- restructures epoch detection to use recording epoch for stim epoch detection
- Use NaNs instead of truncating

Bug fixes:
- Round the duration calculation in `run_feature_vector_extraction` so that
vectors of the same length are produced even when floating point approximations
of times are different.

## [1.0.3] = 2021-02-02
Changed:
- Adds new 'Stimulus contains NaN values' tag and error handling to qc_feature_extractor

Bug fixes:
- Fixed memory leak in method of `EphysNWBData` caused by `@lru_cache` decorator

## [1.0.2] = 2021-01-06

Changed:
- Add features_state information to the pipeline output json
- Improve performance of loading sweeps from NWB2 files by using LRU cache
- More robust error checking when loading time_series

Bug fixes:
- Fix segment length rounding error in the DAT file converter

## [1.0.0] = 2020-06-30

1.0.0 is the first public release of IPFX. As of this version:
- IPFX is now [on pypi](https://pypi.org/project/IPFX/)! You can install it by typing `pip install ipfx` into your terminal.
- IPFX now supports [NeurodataWithoutBorders](https://www.nwb.org) version 2 in place of version 1.
- IPFX supports Python 3 in place of Python 2.
- Numerous features, [documentation](https://ipfx.readthedocs.io/en/latest/) updates, and bugfixes have been incorporated into IPFX.
