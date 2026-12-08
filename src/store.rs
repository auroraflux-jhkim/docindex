use anyhow::{Context, Result};
use memmap2::MmapMut;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

use crate::quant::{sq_decode, sq_encode};

const V2_MAGIC: &[u8; 4] = b"DQVX";
const V2_VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
enum VecFormat {
    V1Raw,
    V2Sq,
}

fn detect_format(path: &Path) -> VecFormat {
    use std::io::Read;
    let Ok(mut file) = File::open(path) else {
        return VecFormat::V2Sq; // new file → v2
    };
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if file_len < 4 {
        return VecFormat::V2Sq; // empty or tiny → v2
    }
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_ok() && &magic == V2_MAGIC {
        VecFormat::V2Sq
    } else {
        VecFormat::V1Raw
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentMeta {
    pub path: String,
    pub title: Option<String>,
    pub source_type: String,
    pub chunk_count: i64,
    #[serde(default)]
    pub file_mtime: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeRecord {
    pub id: i64,
    pub doc_id: i64,
    pub parent_id: Option<i64>,
    pub level: i64,
    pub node_type: String,
    pub title: Option<String>,
    pub content: String,
    pub start_offset: i64,
    pub end_offset: i64,
    pub vector_offset: Option<i64>,
    pub vector_dim: i64,
}

pub struct Store {
    db: Connection,
    vec_path: std::path::PathBuf,
    vector_dim: usize,
}

impl Store {
    pub fn open(db_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(db_dir)?;
        let db_path = db_dir.join("index.db");
        let vec_path = db_dir.join("vectors.bin");

        let db = Connection::open(&db_path)
            .with_context(|| format!("open db: {}", db_path.display()))?;

        db.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS documents (
                 id          INTEGER PRIMARY KEY,
                 path        TEXT UNIQUE NOT NULL,
                 title       TEXT,
                 source_type TEXT,
                 indexed_at  TEXT NOT NULL,
                 chunk_count INTEGER DEFAULT 0,
                 file_mtime  INTEGER DEFAULT 0
             );
             CREATE TABLE IF NOT EXISTS nodes (
                 id            INTEGER PRIMARY KEY,
                 doc_id        INTEGER REFERENCES documents(id),
                 parent_id     INTEGER REFERENCES nodes(id),
                 level         INTEGER NOT NULL,
                 node_type     TEXT NOT NULL,
                 title         TEXT,
                 content       TEXT NOT NULL,
                 start_offset  INTEGER,
                 end_offset    INTEGER,
                 vector_offset INTEGER,
                 vector_dim    INTEGER DEFAULT 768
             );
             CREATE INDEX IF NOT EXISTS idx_nodes_doc    ON nodes(doc_id);
             CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
             CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                 title, content, content=nodes, content_rowid=id
             );",
        )?;

        // Ensure vectors.bin exists
        if !vec_path.exists() {
            File::create(&vec_path)?;
        }

        Ok(Self {
            db,
            vec_path,
            vector_dim: 768,
        })
    }

    pub fn save_document(&self, doc: &DocumentMeta) -> Result<i64> {
        let now = chrono_now();
        self.db.execute(
            "INSERT INTO documents (path, title, source_type, indexed_at, chunk_count, file_mtime)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(path) DO UPDATE SET
               title=excluded.title,
               source_type=excluded.source_type,
               indexed_at=excluded.indexed_at,
               chunk_count=excluded.chunk_count,
               file_mtime=excluded.file_mtime",
            params![
                doc.path,
                doc.title,
                doc.source_type,
                now,
                doc.chunk_count,
                doc.file_mtime
            ],
        )?;

        let doc_id: i64 = self.db.query_row(
            "SELECT id FROM documents WHERE path = ?1",
            params![doc.path],
            |r| r.get(0),
        )?;

        Ok(doc_id)
    }

    /// Look up a document by path. Returns `(doc_id, file_mtime)` or `None`.
    pub fn get_document_by_path(&self, path: &str) -> Result<Option<(i64, i64)>> {
        let mut stmt = self
            .db
            .prepare("SELECT id, file_mtime FROM documents WHERE path = ?1")?;
        let result = stmt
            .query_row(params![path], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
            })
            .optional()?;
        Ok(result)
    }

    /// Delete a document along with all its nodes and FTS entries.
    pub fn delete_document(&self, doc_id: i64) -> Result<()> {
        self.db.execute(
            "DELETE FROM nodes_fts WHERE rowid IN (SELECT id FROM nodes WHERE doc_id = ?1)",
            params![doc_id],
        )?;
        self.db
            .execute("DELETE FROM nodes WHERE doc_id = ?1", params![doc_id])?;
        self.db
            .execute("DELETE FROM documents WHERE id = ?1", params![doc_id])?;
        Ok(())
    }

    /// List all indexed documents as `(doc_id, path)` pairs (used by sync).
    pub fn get_all_documents(&self) -> Result<Vec<(i64, String)>> {
        let mut stmt = self.db.prepare("SELECT id, path FROM documents")?;
        let docs = stmt
            .query_map([], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(docs)
    }

    /// Look up a node by its database ID.
    pub fn get_node_by_id(&self, node_id: i64) -> Result<Option<NodeRecord>> {
        let mut stmt = self.db.prepare(
            "SELECT id, doc_id, parent_id, level, node_type, title, content,
                    start_offset, end_offset, vector_offset, vector_dim
             FROM nodes WHERE id = ?1",
        )?;
        let result = stmt
            .query_row(params![node_id], |row| {
                Ok(NodeRecord {
                    id: row.get(0)?,
                    doc_id: row.get(1)?,
                    parent_id: row.get(2)?,
                    level: row.get(3)?,
                    node_type: row.get(4)?,
                    title: row.get(5)?,
                    content: row.get(6)?,
                    start_offset: row.get(7)?,
                    end_offset: row.get(8)?,
                    vector_offset: row.get(9)?,
                    vector_dim: row.get(10)?,
                })
            })
            .optional()?;
        Ok(result)
    }

    /// Look up a node by its `vector_offset`.
    pub fn get_node_by_vector_offset(&self, offset: i64) -> Result<Option<NodeRecord>> {
        let mut stmt = self.db.prepare(
            "SELECT id, doc_id, parent_id, level, node_type, title, content,
                    start_offset, end_offset, vector_offset, vector_dim
             FROM nodes WHERE vector_offset = ?1",
        )?;
        let result = stmt
            .query_row(params![offset], |row| {
                Ok(NodeRecord {
                    id: row.get(0)?,
                    doc_id: row.get(1)?,
                    parent_id: row.get(2)?,
                    level: row.get(3)?,
                    node_type: row.get(4)?,
                    title: row.get(5)?,
                    content: row.get(6)?,
                    start_offset: row.get(7)?,
                    end_offset: row.get(8)?,
                    vector_offset: row.get(9)?,
                    vector_dim: row.get(10)?,
                })
            })
            .optional()?;
        Ok(result)
    }

    /// Look up a document's file path by `doc_id`.
    pub fn get_document_path(&self, doc_id: i64) -> Result<Option<String>> {
        let mut stmt = self
            .db
            .prepare("SELECT path FROM documents WHERE id = ?1")?;
        let result = stmt
            .query_row(params![doc_id], |row| row.get::<_, String>(0))
            .optional()?;
        Ok(result)
    }

    /// Check whether a document with `doc_id` exists.
    pub fn document_exists(&self, doc_id: i64) -> Result<bool> {
        let count: i64 = self.db.query_row(
            "SELECT COUNT(*) FROM documents WHERE id = ?1",
            params![doc_id],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    pub fn save_nodes(&self, doc_id: i64, nodes: &[NodeRecord]) -> Result<()> {
        // Delete FTS entries first (while node rowids are still present)
        self.db
            .execute(
                "DELETE FROM nodes_fts WHERE rowid IN (SELECT id FROM nodes WHERE doc_id = ?1)",
                params![doc_id],
            )
            .unwrap_or(0);

        // Then delete existing nodes (for re-indexing)
        self.db
            .execute("DELETE FROM nodes WHERE doc_id = ?1", params![doc_id])?;

        // Insert new nodes in order, building an id-remap for parent_id
        let mut local_to_db: std::collections::HashMap<i64, i64> = std::collections::HashMap::new();

        for node in nodes {
            let db_parent_id: Option<i64> = node
                .parent_id
                .and_then(|local| local_to_db.get(&local).copied());

            self.db.execute(
                "INSERT INTO nodes (doc_id, parent_id, level, node_type, title, content,
                                    start_offset, end_offset, vector_offset, vector_dim)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    doc_id,
                    db_parent_id,
                    node.level,
                    node.node_type,
                    node.title,
                    node.content,
                    node.start_offset,
                    node.end_offset,
                    node.vector_offset,
                    node.vector_dim,
                ],
            )?;

            let real_id = self.db.last_insert_rowid();
            local_to_db.insert(node.id, real_id);

            self.db.execute(
                "INSERT INTO nodes_fts (rowid, title, content) VALUES (?1, ?2, ?3)",
                params![real_id, node.title, node.content],
            )?;
        }

        Ok(())
    }

    pub fn save_summary_nodes(&self, doc_id: i64, nodes: &[NodeRecord]) -> Result<()> {
        for node in nodes {
            self.db.execute(
                "INSERT INTO nodes (doc_id, parent_id, level, node_type, title, content,
                                    start_offset, end_offset, vector_offset, vector_dim)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    doc_id,
                    node.parent_id,
                    node.level,
                    node.node_type,
                    node.title,
                    node.content,
                    node.start_offset,
                    node.end_offset,
                    node.vector_offset,
                    node.vector_dim,
                ],
            )?;
            let real_id = self.db.last_insert_rowid();
            self.db.execute(
                "INSERT INTO nodes_fts (rowid, title, content) VALUES (?1, ?2, ?3)",
                params![real_id, node.title, node.content],
            )?;
        }
        Ok(())
    }

    /// Append float32 vectors to vectors.bin. Returns the starting offset (in vectors).
    /// New files are written in v2 (SQ) format. Existing v1 files are appended as v1.
    pub fn append_vectors(&mut self, vectors: &[Vec<f32>]) -> Result<usize> {
        if vectors.is_empty() {
            return Ok(self.vector_count());
        }

        let format = detect_format(&self.vec_path);
        let start_offset = current_vector_count_fmt(&self.vec_path, self.vector_dim, format);

        let file_is_empty = std::fs::metadata(&self.vec_path)
            .map(|m| m.len())
            .unwrap_or(0)
            == 0;

        let mut file = OpenOptions::new().append(true).open(&self.vec_path)?;

        if format == VecFormat::V2Sq {
            // Write v2 header if this is a brand-new file
            if file_is_empty {
                file.write_all(V2_MAGIC)?;
                file.write_all(&V2_VERSION.to_le_bytes())?;
                file.write_all(&(self.vector_dim as u32).to_le_bytes())?;
                file.write_all(&0u32.to_le_bytes())?; // reserved
            }
            for vec in vectors {
                let (quant, min, scale) = sq_encode(vec);
                file.write_all(bytemuck::cast_slice(&quant))?;
                file.write_all(&min.to_le_bytes())?;
                file.write_all(&scale.to_le_bytes())?;
            }
        } else {
            // v1 raw f32 fallback (existing files)
            for vec in vectors {
                for &val in vec {
                    file.write_all(&val.to_le_bytes())?;
                }
            }
        }

        Ok(start_offset)
    }

    /// Load all vectors. Auto-detects v1 (raw f32) or v2 (SQ) format.
    /// Always returns decoded f32 values.
    pub fn load_all_vectors(&self) -> Result<Vec<f32>> {
        let file = File::open(&self.vec_path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Vec::new());
        }

        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let format = detect_format(&self.vec_path);

        match format {
            VecFormat::V1Raw => {
                let floats = len / 4;
                let mut result = Vec::with_capacity(floats);
                for i in 0..floats {
                    let bytes = [
                        mmap[i * 4],
                        mmap[i * 4 + 1],
                        mmap[i * 4 + 2],
                        mmap[i * 4 + 3],
                    ];
                    result.push(f32::from_le_bytes(bytes));
                }
                Ok(result)
            }
            VecFormat::V2Sq => {
                // Header: 16 bytes (magic 4 + version 4 + dim 4 + reserved 4)
                let header_size = 16usize;
                if len <= header_size {
                    return Ok(Vec::new());
                }
                let dim = self.vector_dim;
                // Each vector: dim bytes (i8) + 4 (min f32) + 4 (scale f32)
                let record_size = dim + 8;
                let data = &mmap[header_size..];
                let n_vecs = data.len() / record_size;
                let mut result = Vec::with_capacity(n_vecs * dim);

                for i in 0..n_vecs {
                    let base = i * record_size;
                    let quant_bytes = &data[base..base + dim];
                    let min_bytes = [
                        data[base + dim],
                        data[base + dim + 1],
                        data[base + dim + 2],
                        data[base + dim + 3],
                    ];
                    let scale_bytes = [
                        data[base + dim + 4],
                        data[base + dim + 5],
                        data[base + dim + 6],
                        data[base + dim + 7],
                    ];
                    let min = f32::from_le_bytes(min_bytes);
                    let scale = f32::from_le_bytes(scale_bytes);
                    let quant: &[i8] = bytemuck::cast_slice(quant_bytes);
                    let decoded = sq_decode(quant, min, scale);
                    result.extend_from_slice(&decoded);
                }
                Ok(result)
            }
        }
    }

    /// Load all vectors as a mutable map (used for writes).
    pub fn mmap_mut(&self) -> Result<MmapMut> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.vec_path)?;
        let mmap = unsafe { MmapMut::map_mut(&file)? };
        Ok(mmap)
    }

    pub fn get_tree(&self, doc_id: i64) -> Result<Vec<NodeRecord>> {
        let mut stmt = self.db.prepare(
            "SELECT id, doc_id, parent_id, level, node_type, title, content,
                    start_offset, end_offset, vector_offset, vector_dim
             FROM nodes WHERE doc_id = ?1 ORDER BY id",
        )?;

        let records = stmt
            .query_map(params![doc_id], |row| {
                Ok(NodeRecord {
                    id: row.get(0)?,
                    doc_id: row.get(1)?,
                    parent_id: row.get(2)?,
                    level: row.get(3)?,
                    node_type: row.get(4)?,
                    title: row.get(5)?,
                    content: row.get(6)?,
                    start_offset: row.get(7)?,
                    end_offset: row.get(8)?,
                    vector_offset: row.get(9)?,
                    vector_dim: row.get(10)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(records)
    }

    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<(i64, f32)>> {
        let mut stmt = self.db.prepare(
            "SELECT rowid, -bm25(nodes_fts, 5.0, 1.0) as score \
             FROM nodes_fts WHERE nodes_fts MATCH ?1 ORDER BY score DESC LIMIT ?2",
        )?;

        let results = stmt
            .query_map(params![query, limit as i64], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, f64>(1)? as f32))
            })
            .and_then(|rows| rows.collect::<rusqlite::Result<Vec<_>>>());

        match results {
            Ok(v) => Ok(v),
            Err(e) => {
                eprintln!("warn: fts search failed: {e}");
                Ok(vec![])
            }
        }
    }

    pub fn vector_dim(&self) -> usize {
        self.vector_dim
    }

    pub fn vector_count(&self) -> usize {
        let format = detect_format(&self.vec_path);
        current_vector_count_fmt(&self.vec_path, self.vector_dim, format)
    }

    pub fn doc_count(&self) -> Result<i64> {
        Ok(self
            .db
            .query_row("SELECT COUNT(*) FROM documents", [], |r| r.get(0))?)
    }

    pub fn node_count(&self) -> Result<i64> {
        Ok(self
            .db
            .query_row("SELECT COUNT(*) FROM nodes", [], |r| r.get(0))?)
    }

    /// Extract a single vector slice from pre-loaded flat vector array.
    pub fn vector_slice_from(all_vecs: &[f32], offset: usize, dim: usize) -> Result<&[f32]> {
        let start = offset * dim;
        let end = start + dim;
        if end > all_vecs.len() {
            anyhow::bail!("vector offset out of bounds: offset={offset}, dim={dim}");
        }
        Ok(&all_vecs[start..end])
    }
}

/// Repack vectors.bin from v1 (raw f32) to v2 (SQ int8).
/// Creates a .bak backup of the original. Returns (vec_count, saved_bytes).
pub fn repack_vectors(db_dir: &Path, dim: usize) -> Result<(usize, usize)> {
    let vec_path = db_dir.join("vectors.bin");
    let format = detect_format(&vec_path);
    if format == VecFormat::V2Sq {
        anyhow::bail!("vectors.bin is already v2 format, nothing to do");
    }

    // Read all v1 vectors
    let raw = std::fs::read(&vec_path)
        .with_context(|| format!("read vectors.bin: {}", vec_path.display()))?;
    let vec_count = raw.len() / (dim * 4);
    if raw.len() % (dim * 4) != 0 {
        anyhow::bail!(
            "vectors.bin size {} not divisible by {} (dim={} * 4)",
            raw.len(),
            dim * 4,
            dim
        );
    }

    let original_size = raw.len();

    // Backup
    let bak_path = db_dir.join("vectors.bin.bak");
    std::fs::copy(&vec_path, &bak_path).with_context(|| "create vectors.bin.bak")?;

    // Write v2
    let mut out = File::create(&vec_path)?;
    // Header
    out.write_all(V2_MAGIC)?;
    out.write_all(&V2_VERSION.to_le_bytes())?;
    out.write_all(&(dim as u32).to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;

    // Convert each vector
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    for i in 0..vec_count {
        let start = i * dim;
        let end = start + dim;
        let vec_f32 = &floats[start..end];
        let (quant, min, scale) = sq_encode(vec_f32);
        let quant_bytes: &[u8] = bytemuck::cast_slice(&quant);
        out.write_all(quant_bytes)?;
        out.write_all(&min.to_le_bytes())?;
        out.write_all(&scale.to_le_bytes())?;
    }

    let new_size = 16 + vec_count * (dim + 8);
    let saved = original_size.saturating_sub(new_size);
    Ok((vec_count, saved))
}

fn current_vector_count_fmt(vec_path: &Path, dim: usize, format: VecFormat) -> usize {
    let size = std::fs::metadata(vec_path).map(|m| m.len()).unwrap_or(0) as usize;
    if dim == 0 {
        return 0;
    }
    match format {
        VecFormat::V1Raw => size / (dim * 4),
        VecFormat::V2Sq => {
            let header_size = 16usize;
            if size <= header_size {
                return 0;
            }
            let data_size = size - header_size;
            let record_size = dim + 8; // dim bytes (i8) + 4 (min f32) + 4 (scale f32)
            data_size / record_size
        }
    }
}

fn chrono_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("{secs}")
}
