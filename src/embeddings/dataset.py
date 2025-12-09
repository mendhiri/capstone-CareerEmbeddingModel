"""
Dataset handling and stratified data splitting for career embedding research.
Implements stratified splits by Primary Keyword and contrastive pair generation.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict, Any
import pickle
import os
from pathlib import Path


class CareerDatasetProcessor:
    """Process Djinni dataset for semantic structure analysis."""
    
    def __init__(self, data_path: str, min_words: int = 20, max_tokens: int = 512):
        self.data_path = data_path
        self.min_words = min_words
        self.max_tokens = max_tokens
        
    def load_and_preprocess(self) -> pd.DataFrame:
        """Load and preprocess Djinni dataset."""
        # Load data
        df = pd.read_parquet(self.data_path)
        
        # Filter English only
        df = df[df['Long Description_lang'] == 'en'].copy()
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['Position', 'Company Name', 'Long Description'])
        
        # Filter by description length
        df['word_count'] = df['Long Description'].str.split().str.len()
        df = df[df['word_count'] >= self.min_words]
        
        # Text normalization (light)
        df['Position'] = df['Position'].str.strip()
        df['Long Description'] = df['Long Description'].str.strip()
        
        # Truncate to max tokens (approximate)
        df['Long Description'] = df['Long Description'].str[:self.max_tokens * 4]  # rough estimation
        
        return df[['Position', 'Long Description', 'Primary Keyword', 'Company Name']].reset_index(drop=True)
    
    def create_stratified_splits(self, df: pd.DataFrame, 
                               train_ratio: float = 0.8,
                               val_ratio: float = 0.1,
                               min_samples_per_class: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create stratified train/val/test splits by Primary Keyword."""
        
        # Filter categories with insufficient samples
        keyword_counts = df['Primary Keyword'].value_counts()
        valid_keywords = keyword_counts[keyword_counts >= min_samples_per_class].index
        
        print(f"Original categories: {len(keyword_counts)}")
        print(f"Categories with >={min_samples_per_class} samples: {len(valid_keywords)}")
        print(f"Data retention: {len(df[df['Primary Keyword'].isin(valid_keywords)])} / {len(df)} records")
        
        # Filter dataset to keep only categories with sufficient samples
        df_filtered = df[df['Primary Keyword'].isin(valid_keywords)].copy()
        
        if len(df_filtered) == 0:
            raise ValueError(f"No categories have >= {min_samples_per_class} samples")
        
        # First split: train vs temp (val+test)
        train_df, temp_df = train_test_split(
            df_filtered,
            train_size=train_ratio,
            stratify=df_filtered['Primary Keyword'],
            random_state=42
        )
        
        # Second split: val vs test from temp
        val_size = val_ratio / (1 - train_ratio)  # Adjust for remaining data
        val_df, test_df = train_test_split(
            temp_df,
            train_size=val_size,
            stratify=temp_df['Primary Keyword'],
            random_state=42
        )
        
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
    
    def generate_contrastive_pairs(self, df: pd.DataFrame) -> List[Tuple[str, str, int]]:
        """Generate positive and negative pairs for contrastive learning."""
        pairs = []
        
        # Positive pairs: same job (Position, Long Description)
        for _, row in df.iterrows():
            pairs.append((row['Position'], row['Long Description'], 1))
        
        # Positive pairs: same Primary Keyword
        grouped = df.groupby('Primary Keyword')
        for keyword, group in grouped:
            if len(group) > 1:
                descriptions = group['Long Description'].tolist()
                for i, desc1 in enumerate(descriptions):
                    for j, desc2 in enumerate(descriptions[i+1:], i+1):
                        pairs.append((desc1, desc2, 1))
        
        # Negative pairs: different Primary Keywords
        keywords = df['Primary Keyword'].unique()
        for i, kw1 in enumerate(keywords):
            for kw2 in keywords[i+1:]:
                group1 = df[df['Primary Keyword'] == kw1].sample(min(5, len(df[df['Primary Keyword'] == kw1])))
                group2 = df[df['Primary Keyword'] == kw2].sample(min(5, len(df[df['Primary Keyword'] == kw2])))
                
                for _, row1 in group1.iterrows():
                    for _, row2 in group2.iterrows():
                        pairs.append((row1['Long Description'], row2['Long Description'], 0))
        
        return pairs
    
    def save_splits(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, 
                   output_dir: str = "src/data/processed"):
        """Save the processed splits to disk."""
        os.makedirs(output_dir, exist_ok=True)
        
        train_df.to_pickle(os.path.join(output_dir, "train_split.pkl"))
        val_df.to_pickle(os.path.join(output_dir, "val_split.pkl"))
        test_df.to_pickle(os.path.join(output_dir, "test_split.pkl"))
        
        print(f"Saved splits to {output_dir}")
        print(f"Train: {len(train_df)} samples")
        print(f"Val: {len(val_df)} samples") 
        print(f"Test: {len(test_df)} samples")


class CrossDomainDataProcessor:
    """Process IPB course data for cross-domain analysis."""
    
    def __init__(self, course_data_path: str):
        self.course_data_path = course_data_path
    
    def load_and_preprocess_courses(self) -> pd.DataFrame:
        """Load and preprocess IPB course descriptions."""
        try:
            df = pd.read_csv(self.course_data_path, encoding='utf-8')
        except UnicodeDecodeError:
            # Try with latin-1 encoding if utf-8 fails
            df = pd.read_csv(self.course_data_path, encoding='latin-1')
        
        # Combine course name and description for embedding
        df['course_text'] = df['Nama Mata Kuliah'] + ": " + df['Deskripsi'].fillna("")
        
        return df[['Departemen', 'Nama Mata Kuliah', 'Semester', 'Kategori Mata Kuliah', 'Deskripsi', 'course_text']]
    
    def create_cross_domain_pairs(self, course_df: pd.DataFrame, job_df: pd.DataFrame) -> pd.DataFrame:
        """Create course-job pairs for cross-domain evaluation."""
        # This will be used for semantic alignment analysis
        pairs = []
        
        for _, course in course_df.iterrows():
            for _, job in job_df.sample(min(10, len(job_df))).iterrows():
                pairs.append({
                    'course_name': course['Nama Mata Kuliah'],
                    'course_description': course['Deskripsi'],
                    'course_text': course['course_text'],
                    'job_position': job['Position'],
                    'job_description': job['Long Description'],
                    'job_keyword': job['Primary Keyword']
                })
        
        return pd.DataFrame(pairs)
    
    def save_cross_domain_data(self, cross_domain_df: pd.DataFrame, 
                             output_dir: str = "src/data/processed"):
        """Save cross-domain data for analysis."""
        os.makedirs(output_dir, exist_ok=True)
        cross_domain_df.to_pickle(os.path.join(output_dir, "cross_domain_data.pkl"))
        print(f"Saved cross-domain data: {len(cross_domain_df)} pairs")


def prepare_research_data(djinni_path: str, course_path: str, force_regenerate: bool = False):
    """Main function to prepare all research data."""
    processed_dir = "src/data/processed"
    
    # Check if already processed
    if not force_regenerate and all(os.path.exists(os.path.join(processed_dir, f)) 
                                   for f in ["train_split.pkl", "val_split.pkl", "test_split.pkl"]):
        print("Processed data already exists. Use force_regenerate=True to regenerate.")
        return
    
    # Process career data
    print("Processing Djinni career dataset...")
    career_processor = CareerDatasetProcessor(djinni_path)
    df = career_processor.load_and_preprocess()
    
    train_df, val_df, test_df = career_processor.create_stratified_splits(df)
    career_processor.save_splits(train_df, val_df, test_df)
    
    # Process cross-domain data
    print("Processing cross-domain data...")
    cross_processor = CrossDomainDataProcessor(course_path)
    course_df = cross_processor.load_and_preprocess_courses()
    
    cross_domain_df = cross_processor.create_cross_domain_pairs(course_df, test_df)
    cross_processor.save_cross_domain_data(cross_domain_df)
    
    print("Data preparation complete!")


if __name__ == "__main__":
    prepare_research_data(
        djinni_path="src/data/raw/djinni.parquet",
        course_path="src/data/raw/ipb_mk.csv",
        force_regenerate=True
    )