//! Indexing, dimensionality reduction, clustering, and search algorithms.

pub mod gmm;
pub mod pca;
pub mod search;
pub mod tree;

pub use search::{CollapsedSearch, SearchResult, SearchStrategy, cosine_similarity};
pub use tree::ClusterTree;
