# ADR: docindex v0.3 — Sync, Watch, Export, and Unified Search

- Date: 2026-03-05
- Status: Accepted
- Previous: `docs/adr/2026-03-05-docindex-v02-raptor.md`

## Context

v0.2 introduced the RAPTOR recursive tree for multi-level abstraction search.
v0.3 automates manual indexing and integrates with external unified search systems, evolving `docindex` from a one-off indexing CLI into continuously updated document infrastructure.

## Decisions

### D1: Change Detection — mtime-based
- Choice: Compare `std::fs::Metadata::modified()` against stored `file_mtime`.
- Rationale: Simple and sufficiently accurate; content hashing would require reading every file on every sync.
- Revisit: Switch to a hybrid (mtime + hash) if false-positive re-indexing exceeds 10%.

### D2: File Watching — `notify` 8.2.0 + `notify-debouncer-full`
- Choice: `notify` crate (native OS watcher backend, e.g., FSEvents on macOS / inotify on Linux).
- Rationale: Pure Rust integration, cross-platform, with built-in debouncing to coalesce duplicate filesystem events.
- Revisit: Fall back to `PollWatcher` if needed in Docker/VM environments.

### D3: Export Format — JSON Tree
- Choice: Hierarchical JSON output.
- Rationale: Directly parseable by downstream ingestors and search tools; additional formats (Markdown, DOT) can be added later.

### D4: Unified Search Integration — CLI Backend
- Choice: External search aggregators parse `docindex search --json <query>` output.
- Rationale: Minimal integration footprint for v0.3; native MCP/HTTP servers are planned for v1.0.

### D5: External Tool Integration — CLI Subprocess
- Choice: Invoke `docindex search --json <query>` via subprocess.
- Rationale: Simplest decoupled integration path without managing a long-running daemon.
- Revisit: Switch to the HTTP API if subprocess latency exceeds 100 ms.

### D6: Watch Runtime — `tokio` Async
- Choice: `tokio` runtime with a `blocking_send` bridge from `notify`.
- Rationale: Establishes the async foundation needed for future HTTP/MCP servers and concurrent handling.
- Revisit: Not expected to change.

## Consequences

- Added dependencies: `notify` 8.2.0, `notify-debouncer-full` 0.7.0, `tokio` 1.
- `store.rs`: Added `file_mtime` column and `get_document_by_path()`.
- `cli.rs`: Added `sync`, `watch`, and `export` subcommands.
- External search consumers can plug in `docindex` as a structured document search source.
