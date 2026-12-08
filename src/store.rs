//! Persistent SQLite (`index.db`) and quantized binary vector (`vectors.bin`) storage.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::quant::{sq_decode_into, sq_encode_into};
use crate::types::{DEFAULT_VECTOR_DIM, DocId, NodeId, NodeType, SourceType};

const V2_MAGIC: &[u8; 4] = b"DQVX";
const V2_VERSION: u32 = 2;
const V2_HEADER_SIZE: usize = 16;

const NODE_SELECT_COLUMNS: &str = "id, doc_id, parent_id, level, node_type, title, content, \
                                   start_offset, end_offset, vector_offset, vector_dim";

/// On-disk encoding format of `vectors.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorFormat {
    /// Legacy headerless raw little-endian `f32` values.
    V1Raw,
    /// Version 2 headered per-vector 8-bit scalar-quantized records.
    V2Sq,
}

fn detect_format_from_bytes(bytes: &[u8]) -> VectorFormat {
    if bytes.len() < 4 || &bytes[..4] == V2_MAGIC {
        VectorFormat::V2Sq
    } else {
        VectorFormat::V1Raw
    }
}

fn detect_format(path: &Path) -> VectorFormat {
    let Ok(mut file) = File::open(path) else {
        return VectorFormat::V2Sq;
    };
    let file_len = file.metadata().map_or(0, |m| m.len());
    if file_len < 4 {
        return VectorFormat::V2Sq;
    }
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_ok() && &magic == V2_MAGIC {
        VectorFormat::V2Sq
    } else {
        VectorFormat::V1Raw
    }
}

/// Metadata for an indexed document stored in the `documents` table.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentMeta {
    /// Source file path (unique key in `documents`).
    pub path: String,
    /// Optional document title derived from the root heading or filename.
    pub title: Option<String>,
    /// Input document format (`markdown` or `pdf`).
    pub source_type: SourceType,
    /// Number of structural nodes/chunks indexed for this document.
    pub chunk_count: i64,
    /// File modification timestamp in Unix seconds.
    #[serde(default)]
    pub file_mtime: i64,
}

impl DocumentMeta {
    /// Creates a new [`DocumentMeta`] record.
    pub fn new(
        path: impl Into<String>,
        title: Option<String>,
        source_type: SourceType,
        chunk_count: i64,
        file_mtime: i64,
    ) -> Self {
        Self {
            path: path.into(),
            title,
            source_type,
            chunk_count,
            file_mtime,
        }
    }
}

/// Stored document entry returned by [`Store::get_all_documents_with_mtime`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredDocument {
    /// SQLite document identifier.
    pub id: DocId,
    /// Source file path.
    pub path: String,
    /// Stored file modification time in Unix seconds.
    pub file_mtime: i64,
}

/// A single node in a persisted document or RAPTOR summary tree.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeRecord {
    /// Node identifier (local index before persistence; SQLite row ID after retrieval).
    pub id: NodeId,
    /// Owning document identifier.
    pub doc_id: DocId,
    /// Optional parent node identifier within the same document.
    pub parent_id: Option<NodeId>,
    /// Tree depth (`0` = root, `1..` = headings/sections, higher = summaries).
    pub level: i64,
    /// Structural role of this node.
    pub node_type: NodeType,
    /// Optional heading or summary title.
    pub title: Option<String>,
    /// Text content of this node.
    pub content: String,
    /// Starting byte offset in the source text.
    pub start_offset: i64,
    /// Ending byte offset in the source text.
    pub end_offset: i64,
    /// Optional 0-based vector index inside `vectors.bin`.
    pub vector_offset: Option<i64>,
    /// Dimensionality of the stored embedding vector.
    pub vector_dim: i64,
}

impl NodeRecord {
    /// Creates a new [`NodeRecord`] with default offsets (`0`), no vector offset, and
    /// [`DEFAULT_VECTOR_DIM`].
    #[allow(clippy::cast_possible_wrap)]
    pub fn new(
        id: NodeId,
        doc_id: DocId,
        parent_id: Option<NodeId>,
        level: i64,
        node_type: NodeType,
        title: Option<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            id,
            doc_id,
            parent_id,
            level,
            node_type,
            title,
            content: content.into(),
            start_offset: 0,
            end_offset: 0,
            vector_offset: None,
            vector_dim: DEFAULT_VECTOR_DIM as i64,
        }
    }
}

/// Statistics returned by [`repack_vectors`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepackResult {
    /// Number of vectors migrated to v2 SQ format.
    pub vectors: usize,
    /// Bytes saved on disk compared to the original v1 file.
    pub saved_bytes: usize,
}

/// Combined SQLite + binary vector store rooted in a data directory (`index.db` + `vectors.bin`).
///
/// # Examples
///
/// ```
/// use docindex::{DocumentMeta, SourceType, Store};
///
/// let dir = tempfile::tempdir().unwrap();
/// let store = Store::open(dir.path()).unwrap();
/// let doc_id = store
///     .save_document(&DocumentMeta::new("/tmp/note.md", Some("Note".into()), SourceType::Markdown, 1, 0))
///     .unwrap();
/// assert!(store.document_exists(doc_id).unwrap());
/// ```
pub struct Store {
    db: Connection,
    vec_path: PathBuf,
    vector_dim: usize,
}

impl Store {
    /// Opens or initializes a `docindex` store inside `db_dir`.
    ///
    /// Creates `db_dir`, `index.db` (with WAL mode and FTS5 index), and `vectors.bin` if absent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if directory or file creation fails, or [`Error::Database`] if
    /// SQLite initialization fails.
    pub fn open(db_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(db_dir)?;
        let db_path = db_dir.join("index.db");
        let vec_path = db_dir.join("vectors.bin");

        let db = Connection::open(&db_path)?;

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
             CREATE INDEX IF NOT EXISTS idx_nodes_doc           ON nodes(doc_id);
             CREATE INDEX IF NOT EXISTS idx_nodes_parent        ON nodes(parent_id);
             CREATE INDEX IF NOT EXISTS idx_nodes_vector_offset ON nodes(vector_offset);
             CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                 title, content, content=nodes, content_rowid=id
             );",
        )?;

        if !vec_path.exists() {
            File::create(&vec_path)?;
        }

        Ok(Self {
            db,
            vec_path,
            vector_dim: DEFAULT_VECTOR_DIM,
        })
    }

    /// Inserts or updates a document row by unique `path` and returns its [`DocId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] if the SQLite upsert fails.
    pub fn save_document(&self, doc: &DocumentMeta) -> Result<DocId> {
        let now = unix_now_string();
        let mut upsert = self.db.prepare_cached(
            "INSERT INTO documents (path, title, source_type, indexed_at, chunk_count, file_mtime)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(path) DO UPDATE SET
               title=excluded.title,
               source_type=excluded.source_type,
               indexed_at=excluded.indexed_at,
               chunk_count=excluded.chunk_count,
               file_mtime=excluded.file_mtime",
        )?;
        upsert.execute(params![
            doc.path,
            doc.title,
            doc.source_type.as_str(),
            now,
            doc.chunk_count,
            doc.file_mtime
        ])?;

        let mut select = self
            .db
            .prepare_cached("SELECT id FROM documents WHERE path = ?1")?;
        let doc_id: i64 = select.query_row(params![doc.path], |r| r.get(0))?;

        Ok(DocId::new(doc_id))
    }

    /// Looks up a document by path, returning `(doc_id, file_mtime)` if present.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn get_document_by_path(&self, path: &str) -> Result<Option<(DocId, i64)>> {
        let mut stmt = self
            .db
            .prepare_cached("SELECT id, file_mtime FROM documents WHERE path = ?1")?;
        let result = stmt
            .query_row(params![path], |row| {
                Ok((DocId::new(row.get::<_, i64>(0)?), row.get::<_, i64>(1)?))
            })
            .optional()?;
        Ok(result)
    }

    /// Atomically deletes a document along with all of its nodes and FTS5 entries.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] if any SQLite statement fails.
    pub fn delete_document(&self, doc_id: DocId) -> Result<()> {
        let tx = self.db.unchecked_transaction()?;
        let id = doc_id.get();
        tx.execute(
            "DELETE FROM nodes_fts WHERE rowid IN (SELECT id FROM nodes WHERE doc_id = ?1)",
            params![id],
        )?;
        tx.execute("DELETE FROM nodes WHERE doc_id = ?1", params![id])?;
        tx.execute("DELETE FROM documents WHERE id = ?1", params![id])?;
        tx.commit()?;
        Ok(())
    }

    /// Lists all indexed documents as `(doc_id, path)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn get_all_documents(&self) -> Result<Vec<(DocId, String)>> {
        let mut stmt = self.db.prepare_cached("SELECT id, path FROM documents")?;
        let docs = stmt
            .query_map([], |row| {
                Ok((DocId::new(row.get::<_, i64>(0)?), row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(docs)
    }

    /// Lists all indexed documents with their stored `file_mtime` in a single query.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn get_all_documents_with_mtime(&self) -> Result<Vec<StoredDocument>> {
        let mut stmt = self
            .db
            .prepare_cached("SELECT id, path, file_mtime FROM documents")?;
        let docs = stmt
            .query_map([], |row| {
                Ok(StoredDocument {
                    id: DocId::new(row.get::<_, i64>(0)?),
                    path: row.get(1)?,
                    file_mtime: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(docs)
    }

    /// Looks up a node by its database [`NodeId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn get_node_by_id(&self, node_id: NodeId) -> Result<Option<NodeRecord>> {
        let sql = format!("SELECT {NODE_SELECT_COLUMNS} FROM nodes WHERE id = ?1");
        let mut stmt = self.db.prepare_cached(&sql)?;
        let result = stmt
            .query_row(params![node_id.get()], node_from_row)
            .optional()?;
        Ok(result)
    }

    /// Looks up a node by its 0-based `vector_offset` in `vectors.bin`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn get_node_by_vector_offset(&self, offset: i64) -> Result<Option<NodeRecord>> {
        let sql = format!("SELECT {NODE_SELECT_COLUMNS} FROM nodes WHERE vector_offset = ?1");
        let mut stmt = self.db.prepare_cached(&sql)?;
        let result = stmt.query_row(params![offset], node_from_row).optional()?;
        Ok(result)
    }

    /// Looks up a document's file path by [`DocId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn get_document_path(&self, doc_id: DocId) -> Result<Option<String>> {
        let mut stmt = self
            .db
            .prepare_cached("SELECT path FROM documents WHERE id = ?1")?;
        let result = stmt
            .query_row(params![doc_id.get()], |row| row.get::<_, String>(0))
            .optional()?;
        Ok(result)
    }

    /// Returns `true` if a document with `doc_id` exists in the store.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn document_exists(&self, doc_id: DocId) -> Result<bool> {
        let mut stmt = self
            .db
            .prepare_cached("SELECT EXISTS(SELECT 1 FROM documents WHERE id = ?1)")?;
        let exists: bool = stmt.query_row(params![doc_id.get()], |row| row.get(0))?;
        Ok(exists)
    }

    /// Replaces all nodes (and FTS5 entries) for `doc_id` atomically in a single transaction.
    ///
    /// Parent IDs in `nodes` are remapped from local [`NodeRecord::id`] values to their newly
    /// assigned SQLite row IDs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] if the transaction fails.
    pub fn save_nodes(&self, doc_id: DocId, nodes: &[NodeRecord]) -> Result<()> {
        let tx = self.db.unchecked_transaction()?;
        let doc_raw = doc_id.get();

        // Delete FTS entries first while node rowids are still present.
        let _ = tx.execute(
            "DELETE FROM nodes_fts WHERE rowid IN (SELECT id FROM nodes WHERE doc_id = ?1)",
            params![doc_raw],
        );
        tx.execute("DELETE FROM nodes WHERE doc_id = ?1", params![doc_raw])?;

        let mut local_to_db: HashMap<NodeId, i64> = HashMap::with_capacity(nodes.len());

        {
            let mut insert_node = tx.prepare_cached(
                "INSERT INTO nodes (doc_id, parent_id, level, node_type, title, content,
                                    start_offset, end_offset, vector_offset, vector_dim)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            let mut insert_fts = tx.prepare_cached(
                "INSERT INTO nodes_fts (rowid, title, content) VALUES (?1, ?2, ?3)",
            )?;

            for node in nodes {
                let db_parent_id = node
                    .parent_id
                    .and_then(|local| local_to_db.get(&local).copied());

                insert_node.execute(params![
                    doc_raw,
                    db_parent_id,
                    node.level,
                    node.node_type.as_str(),
                    node.title,
                    node.content,
                    node.start_offset,
                    node.end_offset,
                    node.vector_offset,
                    node.vector_dim,
                ])?;

                let real_id = tx.last_insert_rowid();
                local_to_db.insert(node.id, real_id);

                insert_fts.execute(params![real_id, node.title, node.content])?;
            }
        }

        tx.commit()?;
        Ok(())
    }

    /// Appends RAPTOR summary nodes for `doc_id` without removing existing nodes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] if the transaction fails.
    pub fn save_summary_nodes(&self, doc_id: DocId, nodes: &[NodeRecord]) -> Result<()> {
        if nodes.is_empty() {
            return Ok(());
        }

        let tx = self.db.unchecked_transaction()?;
        let doc_raw = doc_id.get();

        {
            let mut insert_node = tx.prepare_cached(
                "INSERT INTO nodes (doc_id, parent_id, level, node_type, title, content,
                                    start_offset, end_offset, vector_offset, vector_dim)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            let mut insert_fts = tx.prepare_cached(
                "INSERT INTO nodes_fts (rowid, title, content) VALUES (?1, ?2, ?3)",
            )?;

            for node in nodes {
                insert_node.execute(params![
                    doc_raw,
                    node.parent_id.map(NodeId::get),
                    node.level,
                    node.node_type.as_str(),
                    node.title,
                    node.content,
                    node.start_offset,
                    node.end_offset,
                    node.vector_offset,
                    node.vector_dim,
                ])?;
                let real_id = tx.last_insert_rowid();
                insert_fts.execute(params![real_id, node.title, node.content])?;
            }
        }

        tx.commit()?;
        Ok(())
    }

    /// Appends embedding vectors to `vectors.bin`, returning the 0-based starting vector offset.
    ///
    /// New files are written in v2 8-bit scalar-quantized format (`DQVX`); existing legacy v1
    /// files continue appending raw `f32` values until migrated via [`repack_vectors`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if writing to `vectors.bin` fails, or [`Error::InvalidVectorData`]
    /// if the store's vector dimension exceeds `u32::MAX`.
    pub fn append_vectors(&mut self, vectors: &[Vec<f32>]) -> Result<usize> {
        if vectors.is_empty() {
            return Ok(self.vector_count());
        }

        let format = detect_format(&self.vec_path);
        let file_len = std::fs::metadata(&self.vec_path).map_or(0, |m| m.len());
        let start_offset = vector_count_for_size(file_len, self.vector_dim, format);

        let file = OpenOptions::new().append(true).open(&self.vec_path)?;
        let mut writer = BufWriter::new(file);

        match format {
            VectorFormat::V2Sq => {
                if file_len == 0 {
                    write_v2_header(&mut writer, self.vector_dim)?;
                }
                let mut quant_buf = Vec::with_capacity(self.vector_dim);
                for vec in vectors {
                    let (min, scale) = sq_encode_into(vec, &mut quant_buf);
                    writer.write_all(&quant_buf)?;
                    writer.write_all(&min.to_le_bytes())?;
                    writer.write_all(&scale.to_le_bytes())?;
                }
            }
            VectorFormat::V1Raw => {
                for vec in vectors {
                    for &val in vec {
                        writer.write_all(&val.to_le_bytes())?;
                    }
                }
            }
        }
        writer.flush()?;

        Ok(start_offset)
    }

    /// Loads and decodes all vectors from `vectors.bin` as a flat `f32` array of length
    /// `n_vectors * vector_dim`.
    ///
    /// Automatically detects v1 (raw `f32`) and v2 (SQ `u8`) formats.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if reading `vectors.bin` fails.
    pub fn load_all_vectors(&self) -> Result<Vec<f32>> {
        let bytes = std::fs::read(&self.vec_path)?;
        if bytes.is_empty() {
            return Ok(Vec::new());
        }

        match detect_format_from_bytes(&bytes) {
            VectorFormat::V1Raw => {
                let floats = bytes.len() / 4;
                let mut result = Vec::with_capacity(floats);
                for &arr in bytes.as_chunks::<4>().0 {
                    result.push(f32::from_le_bytes(arr));
                }
                Ok(result)
            }
            VectorFormat::V2Sq => {
                if bytes.len() <= V2_HEADER_SIZE {
                    return Ok(Vec::new());
                }
                let dim = self.vector_dim;
                let record_size = dim + 8;
                let data = &bytes[V2_HEADER_SIZE..];
                let n_vecs = data.len() / record_size;
                let mut result = Vec::with_capacity(n_vecs * dim);

                for record in data.chunks_exact(record_size) {
                    let quant_bytes = &record[..dim];
                    let min = f32::from_le_bytes([
                        record[dim],
                        record[dim + 1],
                        record[dim + 2],
                        record[dim + 3],
                    ]);
                    let scale = f32::from_le_bytes([
                        record[dim + 4],
                        record[dim + 5],
                        record[dim + 6],
                        record[dim + 7],
                    ]);
                    sq_decode_into(quant_bytes, min, scale, &mut result);
                }
                Ok(result)
            }
        }
    }

    /// Returns all nodes belonging to `doc_id`, ordered by ascending node ID.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn get_tree(&self, doc_id: DocId) -> Result<Vec<NodeRecord>> {
        let sql = format!("SELECT {NODE_SELECT_COLUMNS} FROM nodes WHERE doc_id = ?1 ORDER BY id");
        let mut stmt = self.db.prepare_cached(&sql)?;

        let records = stmt
            .query_map(params![doc_id.get()], node_from_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(records)
    }

    /// Searches the FTS5 index with 5x title weight, returning `(node_id, positive_bm25_score)`.
    ///
    /// If SQLite rejects malformed FTS5 query syntax, logs a warning and returns an empty list
    /// rather than failing the search.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] if statement preparation fails.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<(NodeId, f32)>> {
        let mut stmt = self.db.prepare_cached(
            "SELECT rowid, -bm25(nodes_fts, 5.0, 1.0) as score \
             FROM nodes_fts WHERE nodes_fts MATCH ?1 ORDER BY score DESC LIMIT ?2",
        )?;

        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let results = stmt
            .query_map(params![query, limit_i64], |row| {
                Ok((
                    NodeId::new(row.get::<_, i64>(0)?),
                    row.get::<_, f64>(1)? as f32,
                ))
            })
            .and_then(|rows| rows.collect::<rusqlite::Result<Vec<_>>>());

        match results {
            Ok(v) => Ok(v),
            Err(e) => {
                eprintln!("warn: fts search failed: {e}");
                Ok(Vec::new())
            }
        }
    }

    /// Returns the configured embedding vector dimension.
    pub const fn vector_dim(&self) -> usize {
        self.vector_dim
    }

    /// Returns the number of vectors currently stored in `vectors.bin`.
    pub fn vector_count(&self) -> usize {
        let format = detect_format(&self.vec_path);
        let size = std::fs::metadata(&self.vec_path).map_or(0, |m| m.len());
        vector_count_for_size(size, self.vector_dim, format)
    }

    /// Returns the total number of indexed documents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn doc_count(&self) -> Result<i64> {
        let mut stmt = self.db.prepare_cached("SELECT COUNT(*) FROM documents")?;
        Ok(stmt.query_row([], |r| r.get(0))?)
    }

    /// Returns the total number of indexed nodes across all documents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Database`] on SQLite query failure.
    pub fn node_count(&self) -> Result<i64> {
        let mut stmt = self.db.prepare_cached("SELECT COUNT(*) FROM nodes")?;
        Ok(stmt.query_row([], |r| r.get(0))?)
    }

    /// Extracts a single vector slice at `offset` from a pre-loaded flat vector buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVectorData`] if `offset * dim + dim` exceeds `all_vecs.len()`.
    pub fn vector_slice_from(all_vecs: &[f32], offset: usize, dim: usize) -> Result<&[f32]> {
        let start = offset.checked_mul(dim).ok_or_else(|| {
            Error::InvalidVectorData(format!(
                "vector offset overflow: offset={offset}, dim={dim}"
            ))
        })?;
        let end = start.checked_add(dim).ok_or_else(|| {
            Error::InvalidVectorData(format!(
                "vector offset overflow: offset={offset}, dim={dim}"
            ))
        })?;
        all_vecs.get(start..end).ok_or_else(|| {
            Error::InvalidVectorData(format!(
                "vector offset out of bounds: offset={offset}, dim={dim}"
            ))
        })
    }
}

/// Migrates a legacy v1 (raw `f32`) `vectors.bin` file to v2 (8-bit scalar quantization).
///
/// Creates a `vectors.bin.bak` backup of the original file before rewriting.
///
/// # Errors
///
/// Returns [`Error::AlreadyRepacked`] if the file is already in v2 format,
/// [`Error::InvalidVectorData`] if the byte length is not a multiple of `dim * 4`, or
/// [`Error::Io`] on filesystem failure.
pub fn repack_vectors(db_dir: &Path, dim: usize) -> Result<RepackResult> {
    if dim == 0 {
        return Err(Error::InvalidVectorData(
            "vector dimension must be non-zero".to_string(),
        ));
    }

    let vec_path = db_dir.join("vectors.bin");
    let raw = std::fs::read(&vec_path)?;
    if detect_format_from_bytes(&raw) == VectorFormat::V2Sq {
        return Err(Error::AlreadyRepacked);
    }

    let stride = dim * 4;
    if raw.len() % stride != 0 {
        return Err(Error::InvalidVectorData(format!(
            "vectors.bin size {} not divisible by {stride} (dim={dim} * 4)",
            raw.len()
        )));
    }

    let vec_count = raw.len() / stride;
    let original_size = raw.len();

    let bak_path = db_dir.join("vectors.bin.bak");
    std::fs::copy(&vec_path, &bak_path)?;

    let out_file = File::create(&vec_path)?;
    let mut writer = BufWriter::new(out_file);
    write_v2_header(&mut writer, dim)?;

    let mut f32_buf = Vec::with_capacity(dim);
    let mut quant_buf = Vec::with_capacity(dim);

    for raw_vec in raw.chunks_exact(stride) {
        f32_buf.clear();
        for &arr in raw_vec.as_chunks::<4>().0 {
            f32_buf.push(f32::from_le_bytes(arr));
        }
        let (min, scale) = sq_encode_into(&f32_buf, &mut quant_buf);
        writer.write_all(&quant_buf)?;
        writer.write_all(&min.to_le_bytes())?;
        writer.write_all(&scale.to_le_bytes())?;
    }
    writer.flush()?;

    let new_size = V2_HEADER_SIZE + vec_count * (dim + 8);
    let saved_bytes = original_size.saturating_sub(new_size);

    Ok(RepackResult {
        vectors: vec_count,
        saved_bytes,
    })
}

fn write_v2_header(writer: &mut impl Write, dim: usize) -> Result<()> {
    let dim_u32 = u32::try_from(dim)
        .map_err(|_| Error::InvalidVectorData(format!("vector dimension exceeds u32: {dim}")))?;
    writer.write_all(V2_MAGIC)?;
    writer.write_all(&V2_VERSION.to_le_bytes())?;
    writer.write_all(&dim_u32.to_le_bytes())?;
    writer.write_all(&0u32.to_le_bytes())?;
    Ok(())
}

fn node_from_row(row: &Row<'_>) -> rusqlite::Result<NodeRecord> {
    let raw_type: String = row.get(4)?;
    let node_type = raw_type.parse::<NodeType>().unwrap_or(NodeType::Section);
    Ok(NodeRecord {
        id: NodeId::new(row.get(0)?),
        doc_id: DocId::new(row.get(1)?),
        parent_id: row.get::<_, Option<i64>>(2)?.map(NodeId::new),
        level: row.get(3)?,
        node_type,
        title: row.get(5)?,
        content: row.get(6)?,
        start_offset: row.get(7)?,
        end_offset: row.get(8)?,
        vector_offset: row.get(9)?,
        vector_dim: row.get(10)?,
    })
}

fn vector_count_for_size(size_u64: u64, dim: usize, format: VectorFormat) -> usize {
    let Ok(size) = usize::try_from(size_u64) else {
        return 0;
    };
    if dim == 0 {
        return 0;
    }
    match format {
        VectorFormat::V1Raw => size / (dim * 4),
        VectorFormat::V2Sq => {
            if size <= V2_HEADER_SIZE {
                return 0;
            }
            let data_size = size - V2_HEADER_SIZE;
            let record_size = dim + 8;
            data_size / record_size
        }
    }
}

fn unix_now_string() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    secs.to_string()
}
