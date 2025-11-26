# Career Embedding Model Evaluation Report

Generated on: 2025-11-26 20:13:58

## Summary

- **Evaluation samples**: 1,536
- **Improved metrics**: 5
- **Degraded metrics**: 0
- **Overall improvement**: +6.56%

## Semantic Textual Similarity (STS) Metrics

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| Spearman Correlation | 0.3563 | 0.4168 | +16.99% |
| Pearson Correlation | 0.3700 | 0.4189 | +13.22% |
| Cosine Similarity Gap | 0.0931 | 0.1199 | +0.00% |

## Retrieval Quality Metrics

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| Mean Reciprocal Rank (MRR) | 0.8405 | 0.8649 | +2.89% |
| AUC (ROC-AUC) | 0.7158 | 0.7524 | +5.12% |
| Average Precision | 0.6017 | 0.6471 | +7.53% |
| Hit Rate@5 | 0.5338 | 0.5398 | +1.13% |

## Interpretation

The evaluation compares the base model (sentence-transformers/all-MiniLM-L6-v2) with the fine-tuned career-specific model using:

1. **STS Metrics**: Measure how well similarity scores correlate with human judgment
2. **Retrieval Metrics**: Evaluate performance for content-based filtering applications

Higher values indicate better performance for all metrics.
