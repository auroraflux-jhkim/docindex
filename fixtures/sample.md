# RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval

## Abstract

Retrieval-augmented language models can better adapt to changes in world state and incorporate long-tail knowledge. However, most existing methods retrieve only short contiguous chunks from a retrieval corpus, limiting holistic understanding of the overall document context.

## Introduction

The challenge of effectively retrieving information from large document collections has driven significant research in information retrieval and natural language processing.

### Motivation

Traditional RAG systems split documents into fixed-size chunks and retrieve based on surface-level similarity. This approach loses the hierarchical structure inherent in most documents.

### Contributions

We introduce RAPTOR, which constructs a tree of summaries from the bottom up, enabling retrieval at multiple levels of abstraction.

## Methods

### Text Segmentation

We segment the retrieval corpus into short, contiguous texts of length 100.

### Clustering

We use UMAP for dimensionality reduction followed by Gaussian Mixture Models for soft clustering.

#### UMAP Configuration

UMAP reduces the high-dimensional embeddings to a lower-dimensional space suitable for clustering.

#### GMM Parameters

The number of clusters is determined using the Bayesian Information Criterion (BIC).

### Summarization

Clustered texts are summarized using GPT-3.5-turbo to create parent nodes in the tree.

## Experiments

### Datasets

We evaluate on NarrativeQA, QASPER, and QuALITY benchmarks.

### Results

RAPTOR achieves state-of-the-art on QuALITY with 82.6% accuracy, a 20% improvement over previous SOTA.

## Conclusion

RAPTOR demonstrates that recursive summarization and tree-organized retrieval significantly improve performance on complex reasoning tasks.
