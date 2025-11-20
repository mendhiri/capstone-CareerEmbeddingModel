"""Embedding model configuration and utilities."""
from sentence_transformers import SentenceTransformer, SentenceTransformerModelCardData
from sentence_transformers.losses import MultipleNegativesRankingLoss, CosineSimilarityLoss
from typing import Optional


def create_embedding_model(
    model_name: str = "microsoft/mpnet-base",
    model_description: str = "MPNet base trained on career embedding data",
    language: str = "en"
) -> SentenceTransformer:
    """Create and configure embedding model."""
    model = SentenceTransformer(
        model_name,
        model_card_data=SentenceTransformerModelCardData(
            language=language,
            license="apache-2.0",
            model_name=model_description,
        )
    )
    return model


def create_loss_function(
    model: SentenceTransformer,
    loss_type: str = "multiple_negatives_ranking"
) -> object:
    """Create loss function for training."""
    if loss_type == "multiple_negatives_ranking":
        return MultipleNegativesRankingLoss(model)
    elif loss_type == "cosine_similarity":
        return CosineSimilarityLoss(model)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def get_model_info(model: SentenceTransformer) -> dict:
    """Get model information for logging."""
    return {
        "model_name": model._modules["0"].auto_model.config.name_or_path,
        "max_seq_length": model.max_seq_length,
        "device": str(model.device),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
    }