# lbfgs 1.2.4

* Fixed a memory leak in the C++ routine behind `lbfgs()`. Each call allocated
  two evaluator objects (one for the objective, one for the gradient) and never
  freed them, which valgrind reported as 64 bytes "definitely lost" per call.
  `std::unique_ptr` now owns the two objects (#1, Benjamin Christoffersen).
* `lbfgs()` is faster for problems with many parameters. The C++ routine now
  returns a list, and the result is no longer assembled one element at a time
  in R (#1, Benjamin Christoffersen).
* `src/lbfgs.cc` includes `<memory>` for `std::unique_ptr`. The earlier
  `<memory.h>` did not compile with current compilers (Noah Song).
* The vignette is built with knitr (#1, Benjamin Christoffersen), and its
  RcppArmadillo example compiles with current versions of Armadillo
  (Noah Song).
* The links in the vignette and in `README.md` use their current addresses.
