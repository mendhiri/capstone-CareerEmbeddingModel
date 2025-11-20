# Career Embedding Training Pipeline

Unsupervised embedding training pipeline with MLflow logging for Career Embedding Model project using Djinni job posting data.

## Overview

This project trains career-specific embedding models using **unsupervised learning** on job posting data from Djinni. The pipeline automatically creates training pairs from similar job positions and fine-tunes embedding models for career-related semantic search.

## Setup

1. **Install dependencies:**
```bash
uv add "accelerate>=0.26.0" sentence-transformers mlflow datasets scikit-learn numpy
```

2. **Activate virtual environment:**
```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows Command Prompt
.venv\Scripts\activate.bat

# Unix/Linux  
source .venv/bin/activate
```

3. **Verify installation:**
```bash
python -c "import sentence_transformers, mlflow; print('Dependencies OK')"
```

**Note**: Make sure to always activate the virtual environment before running training scripts.

## Dataset

**Main Dataset**: `src/data/raw/djinni.parquet` 
- **Source**: Djinni job posting data
- **Size**: ~141,897 job postings
- **Fields**: Position, Description, Company, Keywords, etc.
- **Training Approach**: Unsupervised pair generation

**Training Pair Generation**:
- **Positive pairs**: Jobs with similar position titles/keywords
- **Negative pairs**: Jobs from different position categories
- **Automatic labeling**: Based on position similarity

## Quick Start

### 1. Unsupervised Career Training (Recommended)
Main training approach using career data:

```bash
# Default unsupervised training
python run_embed.py

# With custom parameters
python run_embed.py \
    --model-name sentence-transformers/all-MiniLM-L6-v2 \
    --epochs 5 \
    --batch-size 32 \
    --output-dir models/my-career-embedding
```

### 2. Example Training Script
Quick demonstration:

```bash
python example_train.py
```

### 3. Simple Training (Testing)
For environment testing:

```bash
python simple_train.py
```

## Training Approaches

### Unsupervised Learning (Primary)
```bash
# Career data training
python run_embed.py --unsupervised

# Custom parameters
python run_embed.py \
    --data-path src/data/raw/djinni.parquet \
    --experiment-name my-career-embedding \
    --epochs 3 \
    --batch-size 16
```

### Supervised Learning (Optional)
```bash
# Supervised with custom pairs
python run_embed.py --supervised --data-path data/embed_pairs.csv

# Supervised with All-NLI dataset
python run_embed.py --supervised
```

## File Structure

```
src/
├── embeddings/
│   ├── dataset.py       # Career data loading + pair generation
│   ├── model.py         # Model configuration  
│   └── train.py         # Training logic (supervised + unsupervised)
└── utils/
    ├── mlflow.py        # MLflow experiment tracking
    └── seed.py          # Random seed utilities

data/
└── embed_pairs.csv      # Optional supervised pairs

src/data/raw/
└── djinni.parquet       # Main career dataset (unsupervised)

models/                  # Output directory for trained models
```

## Training Parameters

**Core Parameters:**
- `--model-name`: Base model (default: all-MiniLM-L6-v2)
- `--epochs`: Training epochs (default: 3)
- `--batch-size`: Batch size (default: 16)  
- `--learning-rate`: Learning rate (default: 2e-5)

**Training Mode:**
- `--unsupervised`: Use career data (default: True)
- `--supervised`: Use labeled pairs (default: False)
- `--data-path`: Dataset file path

**MLflow Tracking:**
- `--experiment-name`: MLflow experiment name
- `--run-name`: MLflow run name

## MLflow Tracking

1. **Start MLflow UI:**
```bash
mlflow ui
```

2. **Open browser**: http://localhost:5000

3. **View experiments**:
   - Parameters: Model config, training settings
   - Metrics: Training loss, evaluation metrics
   - Artifacts: Trained model files

## Model Loading & Usage

After training:

```python
from sentence_transformers import SentenceTransformer

# Load trained model
model = SentenceTransformer("models/career-embedding")

# Encode career-related texts
job_descriptions = [
    "Python developer position",
    "Data scientist role", 
    "Frontend engineer job"
]

embeddings = model.encode(job_descriptions)
print(f"Embeddings shape: {embeddings.shape}")

# Compute similarity
from sklearn.metrics.pairwise import cosine_similarity
similarity_matrix = cosine_similarity(embeddings)
```

## Kaggle Workflow

For Kaggle training:

1. **Upload data** to `/kaggle/input/career-data/djinni.parquet`
2. **Run training**:
```python
# In Kaggle notebook
from src.embeddings.train import train_embedding_model_unsupervised

model = train_embedding_model_unsupervised(
    data_path="/kaggle/input/career-data/djinni.parquet",
    output_dir="/kaggle/working/career-embedding",
    num_epochs=3
)

# Save and upload to HuggingFace
model.save_pretrained("/kaggle/working/career-embedding")
model.push_to_hub("username/career-embedding")
```

## Technical Details

**Pair Generation Strategy:**
1. Group jobs by position keywords (first 3 words)
2. Generate positive pairs within same groups
3. Generate negative pairs across different groups
4. Balance positive/negative ratio

**Model Architecture:**
- Base model: SentenceTransformer (all-MiniLM-L6-v2)
- Loss function: MultipleNegativesRankingLoss
- Evaluation: InformationRetrievalEvaluator on career data

**Training Features:**
- Automatic mixed precision (FP16/BF16)
- Gradient accumulation support
- Early stopping on evaluation loss
- Comprehensive MLflow logging