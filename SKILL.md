# docindex

Hierarchical document indexer for Markdown and PDF files with hybrid vector + SQLite FTS5 search.

## Rules

- Supported extensions: `.md`, `.markdown`, `.pdf` (`.txt` is ignored)
- Maximum query length: 500 characters (no ASCII control characters)
- Default `--db` path: `~/.docindex`
- Default `--model` path: `~/.docindex/models/nomic-embed-text-v1.5`
- Use `sync --dry-run` or `bulk --dry-run` to preview changes before modifying the database

## Usage

```bash
# Index a single file
docindex index ~/documents/paper.pdf

# Sync top-level files in a directory (non-recursive)
docindex sync ~/documents
docindex sync ~/documents --dry-run

# Bulk-index directories recursively (loads the model once)
docindex bulk ~/documents ~/notes
docindex bulk ~/documents --dry-run

# Search (compact JSON by default; add --json for content/path/title)
docindex search "query" --top 5 --json

# Inspect or export a document tree
docindex tree 1 --depth 2
docindex export 1

# Database statistics
docindex info

# Print JSON Schema for parameters
docindex schema --list
docindex schema search
docindex schema info

# Start MCP and/or HTTP server (default HTTP port: 8400)
docindex serve --mcp
docindex serve --http --port 8400
docindex serve --all --port 8400
```

## Tree Structure

Documents are parsed into a hierarchical node tree (Markdown headings or PDF paragraphs) stored in SQLite (`index.db`) alongside quantized embeddings (`vectors.bin`).

## `sync` vs `bulk`

- `sync`: Scans top-level files only (non-recursive). Adds new files, re-indexes modified files (by mtime), and deletes removed files from the index.
- `bulk`: Recursively walks all subdirectories (skipping hidden directories, `node_modules`, `target`, `vendor`, `__pycache__`, `test-results`, and files >= 512 KB) and loads the embedding model once.

## Error Codes

All errors are printed to `stderr` as JSON (`{"error":"msg","code":"CODE"}`) with exit code `1`:

| Code | Meaning |
|------|---------|
| `VALIDATION_FAILED` | Query exceeds 500 chars, contains control characters, or path traversal detected |
| `NOT_FOUND` | Document, file, or schema command not found |
| `DB_ERROR` | SQLite / database error |
| `INTERNAL_ERROR` | Unexpected internal error |
