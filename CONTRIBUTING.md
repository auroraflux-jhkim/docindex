# Contributing to docindex

Contributions are welcome! Please keep changes focused, well-tested, and consistent with the project's local-first design.

## Prerequisites

- Rust 1.92+ (edition 2024; `rust-toolchain.toml` selects `stable` with `rustfmt` and `clippy`)
- Optional: [`cargo-deny`](https://github.com/EmbarkStudios/cargo-deny) for checking dependency licenses and advisories

## Local Development Checks

Before opening a pull request, run the same checks enforced by CI:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --doc
cargo deny check
cargo audit
```

Notes on tests:
- Embedding tests that require `nomic-embed-text-v1.5` skip automatically if the model is not installed at `~/.docindex/models/nomic-embed-text-v1.5`.
- Tests requiring a local `mlx_lm.server` are marked `#[ignore]`.
- `Cargo.toml` enforces `unsafe_code = "forbid"`, `clippy::pedantic`, and denies `unwrap_used`/`expect_used`/`panic` in non-test code (tests are exempted via `clippy.toml`).

## Pull Request Expectations

- Open an issue first for substantial architectural or CLI changes.
- Keep PRs small and focused on one problem or feature.
- Add or update unit/integration tests covering your changes.
- Ensure all CI checks (`fmt`, `clippy`, `test`, `cargo-deny`) pass.
- Update `README.md` and `CHANGELOG.md` when changing user-facing behavior.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
