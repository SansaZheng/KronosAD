# Active: GPU qualification, then four paired benchmarks

Executor: Codex directly; route kb-corrector-20261212-v1; venue none. [Task prompt](prompts/001-implement-qualify.md). Scientific source:732df102d67ebac7289aa28001825efc98b80801.

CPU gate j-1212-4bdade passed70 tests in30.18s on the complete CQ archive, Python3.13.18. GitHub Actions also passed. Prior archive-provenance failures and local missing-data limitations are retained in qualification.json. No numerical protocol was changed.

GPU actual-data smoke j-1212-c6a7e5 is assigned. The four complete three-seed jobs depend on it: sapienza_15S j-1212-a28d8b; sd_stock j-1212-9c794e; sd_crypto j-1212-ffce3c; tabformer j-1212-1d4e8a. All use the same pinned source and supervised-information controls. No enhanced financial test result has been observed or claimed. Full completion still requires actual outputs, independent verification, statistical reporting and main-branch publication.
