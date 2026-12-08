# RAPTOR: Recursive Tree-Organized Retrieval Overview

## Abstract

Document retrieval pipelines often rely on flat chunking, which can miss relationships across distant sections of a long document. This synthetic sample describes a RAPTOR-style recursive summarization and tree-organized retrieval workflow for testing hierarchical document indexing.

## Introduction

Indexing structured technical notes and reports benefits from preserving both fine-grained paragraphs and high-level section summaries in a single searchable index.

### Motivation

Fixed-size chunk retrieval focuses on local keyword or vector similarity and discards heading hierarchy. Building summary layers above leaf chunks enables queries to match either broad themes or specific details.

### Key Ideas

A bottom-up tree index clusters related passages and generates parent summary nodes so retrieval can operate across multiple levels of abstraction.

## Methods

### Text Segmentation

Input documents are parsed along structural boundaries such as headings and paragraphs, then split into bounded text chunks suitable for embedding models.

### Clustering

Dense node embeddings are reduced in dimensionality and grouped with Gaussian Mixture Models so a single passage can softly belong to more than one topic cluster.

#### Dimensionality Reduction

Projecting high-dimensional vectors into a compact subspace improves clustering stability on small and medium document sets.

#### Cluster Selection

The number of mixture components can be selected automatically using the Bayesian Information Criterion (BIC) across candidate cluster counts.

### Summarization

Each cluster of leaf or intermediate nodes is condensed into a concise parent summary node, repeating recursively until a root summary layer is reached.

## Evaluation

### Test Scenarios

Synthetic retrieval checks compare collapsed-tree search against top-down tree traversal on multi-section technical documents.

### Observations

Hierarchical indexing lets broad conceptual queries match upper summary nodes while targeted factual queries still surface the underlying leaf passages.

## Conclusion

Recursive summarization and tree-organized retrieval provide a compact structure for multi-level document search in local indexing tools.
