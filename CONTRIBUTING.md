# Contributing to docindex

Contributions are welcome! Please keep changes focused, well-tested, and consistent with the project's local-first design.

## Prerequisites

- Rust 1.92+ (edition 2021)
- Optional: [`cargo-deny`](https://github.com/EmbarkStudios/cargo-deny) for checking dependency licenses and advisories

## Local Development Checks

Before opening a pull request, run the same checks enforced by CI:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo deny check
```

Notes on tests:
- Embedding tests that require `nomic-embed-text-v1.5` skip automatically if the model is not installed at `~/.docindex/models/nomic-embed-text-v1.5`.
- Tests requiring a local `mlx_lm.server` are marked `#[ignore]`.
- Debug-mode PCA tests compute a 768x768 eigendecomposition and take a few minutes total; `cargo test --release` runs significantly faster during iteration.

## Pull Request Expectations

- Open an issue first for substantial architectural or CLI changes.
- Keep PRs small and focused on one problem or feature.
- Add or update unit/integration tests covering your changes.
- Ensure all CI checks (`fmt`, `clippy`, `test`, `cargo-deny`) pass.
- Update `README.md` and `CHANGELOG.md` when changing user-facing behavior.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
