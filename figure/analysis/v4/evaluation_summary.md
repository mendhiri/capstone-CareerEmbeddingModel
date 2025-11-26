# Career Embedding Model Evaluation Report

Generated on: 2025-11-26 21:04:22

## Summary

- **Evaluation samples**: 1,629
- **Improved metrics**: 4
- **Degraded metrics**: 1
- **Overall improvement**: +35.54%

## Semantic Textual Similarity (STS) Metrics

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| Spearman Correlation | 0.3881 | 0.7491 | +93.01% |
| Pearson Correlation | 0.3967 | 0.7446 | +87.71% |
| Cosine Similarity Gap | 0.0986 | 0.2630 | +0.00% |

## Retrieval Quality Metrics

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| Mean Reciprocal Rank (MRR) | 0.8757 | 0.9165 | +4.66% |
| AUC (ROC-AUC) | 0.7301 | 0.9441 | +29.32% |
| Average Precision | 0.6595 | 0.9077 | +37.63% |
| Hit Rate@5 | 0.5422 | 0.5343 | -1.47% |

## Interpretation

The evaluation compares the base model (sentence-transformers/all-MiniLM-L6-v2) with the fine-tuned career-specific model using:

1. **STS Metrics**: Measure how well similarity scores correlate with human judgment
2. **Retrieval Metrics**: Evaluate performance for content-based filtering applications

Higher values indicate better performance for all metrics.
