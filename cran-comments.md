## Resubmission

This is a resubmission. Version 1.2.3 did not pass the incoming checks, because
URLs in `inst/doc/Vignette.pdf` and `README.md` were not in canonical form or
had moved. In version 1.2.4 they use the canonical CRAN and R-project forms,
DOIs, or the new location.

## Submission

This release fixes a memory leak in `src/lbfgs.cc` and `src/evaluate.h` identified
by the valgrindExtra checks of the Dire package
(<https://www.stats.ox.ac.uk/pub/bdr/memtests/valgrindExtra/Dire.out>).

It also includes two earlier changes that were not yet released: `lbfgs()` is
faster for problems with many parameters, and the vignette is built with knitr.

The maintainer's email address changed from acoppola@stanford.edu to
antonio.coppola@chicagobooth.edu, because he moved to the University of Chicago.

The source package was built with `R CMD build --compact-vignettes=both`.

## Test environments

* Windows Server 2022, x86_64, R-devel (R-hub)
* Ubuntu 26.04, x86_64, R-devel (R-hub)
* Fedora 44, x86_64, R-devel with valgrind (R-hub)
* Ubuntu 26.04, aarch64, R-devel
* Debian testing, aarch64, R 4.6.2

## R CMD check results

0 errors | 0 warnings | 1 note

* checking CRAN incoming feasibility: "New maintainer". The maintainer is the
  same person with a new email address (see above).

## valgrind

`R CMD check --use-valgrind` reports no errors and no lost memory for lbfgs.
The tests of Dire 2.2.0, which showed 256 bytes "definitely lost" with
lbfgs 1.2.1.2, show no lost memory with this version.

## Reverse dependencies

The 7 CRAN packages that depend on or import lbfgs (capnet, Dire, FactorHet,
GauPro, GCEstim, hierSDR, splitfngr) pass `R CMD check` with this version.
