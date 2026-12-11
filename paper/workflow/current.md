# Active: archive-compatible qualification before four paired benchmarks

Executor: Codex directly, route kb-corrector-20261212-v1, venue none. [Fixed task prompt](prompts/001-implement-qualify.md).

CQ diagnostic identified the actual failure: the pinned GitHub source archive has no .git directory; the run attempted git rev-parse. Diagnostic j-1212-136b1f passed60 tests and failed the end-to-end provenance call. Its predecessor j-1212-06ce6f failed with an obscured log. Both are retained. The separate dependency warnings were not the observed test failure.

The provenance fix requires a full CQ-pinned KB_SOURCE_COMMIT for archives and records actual source SHA256 fingerprints. No model, data split, training budget or enhancement-selection rule changed. Local code/evidence/legacy algorithm checks:50 passed, including a six-fit/21-record synthetic end-to-end independent checkpoint replay. Local full-data tests cannot run in the sparse checkout (12 missing-data failures,49 passed); CQ's diagnostic confirmed all corresponding data tests passed with the complete source archive.

Independent NumPy metrics, validation-only threshold enumeration, checkpoint replay, paired group statistics and honest aggregate report generation are implemented. Statistical details were fixed before any enhanced test results. Next: replace the blocked CQ chain with one archive-compatible pinned source, require70 CPU checks, then actual-shape GPU smoke and four complete three-seed batches. Free Kaggle only; no paid rentals or Colab CU. No enhanced performance result has been observed or claimed.
