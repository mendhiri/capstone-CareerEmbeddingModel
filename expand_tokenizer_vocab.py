"""
Expand tokenizer vocabulary with career-specific terms
"""

import logging
import os
import pandas as pd
from collections import Counter
import re
from pathlib import Path
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TokenizerExpander:
    """Expand tokenizer vocabulary with domain-specific terms"""
    
    def __init__(self, model_path: str = "models/career-embedding"):
        self.model_path = model_path
        self.original_model = None
        self.tokenizer = None
        
    def load_model(self):
        """Load the original fine-tuned model"""
        logger.info("Loading original fine-tuned model...")
        self.original_model = SentenceTransformer(self.model_path)
        self.tokenizer = self.original_model._modules['0'].tokenizer
        logger.info(f"Original vocabulary size: {len(self.tokenizer.get_vocab())}")
        
    def extract_career_terms_from_data(self, data_path: str = "src/data/raw/djinni.parquet") -> Counter:
        """Extract career-specific terms from Djinni dataset"""
        logger.info("Extracting career terms from dataset...")
        
        df = pd.read_parquet(data_path)
        logger.info(f"Loaded {len(df)} job postings")
        
        # Combine position titles and descriptions
        all_text = []
        for _, row in df.iterrows():
            position = str(row.get('Position', ''))
            description = str(row.get('Long Description', ''))
            all_text.append(f"{position} {description}")
        
        # Extract terms
        career_terms = []
        for text in all_text:
            # Find potential career terms (camelCase, tech terms, etc.)
            terms = re.findall(r'\b[A-Z][a-z]*(?:[A-Z][a-z]*)*\b', text)  # CamelCase
            terms += re.findall(r'\b[a-zA-Z]+\.[a-zA-Z]+\b', text)  # file.extension
            terms += re.findall(r'\b[A-Z]{2,}\b', text)  # UPPERCASE
            career_terms.extend(terms)
        
        term_freq = Counter(career_terms)
        logger.info(f"Found {len(term_freq)} unique career terms")
        
        return term_freq
    
    def get_priority_terms(self) -> list:
        """Get high-priority career terms to add"""
        priority_terms = [
            # Modern frameworks
            "FastAPI", "Vue.js", "Node.js", "Next.js", "Nuxt.js",
            "TypeScript", "JavaScript", "React.js", "Angular.js",
            
            # Databases and tools
            "PostgreSQL", "MongoDB", "Redis", "ElasticSearch",
            "Docker", "Kubernetes", "Jenkins", "GitLab", "GitHub",
            
            # Cloud platforms
            "AWS", "Azure", "GCP", "Heroku", "Vercel", "Netlify",
            
            # Programming languages
            "Python", "Java", "Kotlin", "Swift", "Golang", "Rust",
            
            # Ukrainian career terms
            "віддалено", "Київ", "Харків", "Львів", "Одеса",
            "розробник", "програміст", "аналітик", "менеджер",
            "стажер", "джуніор", "сеньйор", "лід",
            
            # Job types
            "Frontend", "Backend", "Fullstack", "DevOps", "DataScience",
            "MachineLearning", "ArtificialIntelligence", "QualityAssurance",
            
            # Companies (common in Ukraine)
            "EPAM", "SoftServe", "GlobalLogic", "Luxoft", "Ciklum"
        ]
        
        return priority_terms
    
    def check_fragmentation(self, terms: list) -> dict:
        """Check which terms are heavily fragmented"""
        fragmentation_report = {}
        
        for term in terms:
            tokens = self.tokenizer.tokenize(term)
            token_count = len(tokens)
            
            # Consider fragmented if single word becomes >2 tokens
            # or compound word becomes >3 tokens
            is_fragmented = token_count > 3 if '.' in term or term.count(term.upper()) > 1 else token_count > 2
            
            fragmentation_report[term] = {
                'tokens': tokens,
                'token_count': token_count,
                'is_fragmented': is_fragmented,
                'fragmentation_score': token_count / len(term.replace('.', ''))
            }
        
        return fragmentation_report
    
    def create_expanded_vocabulary(self, new_terms: list, output_dir: str = "models/career-embedding-expanded"):
        """Create expanded vocabulary and save new tokenizer"""
        
        if not self.tokenizer:
            raise ValueError("Tokenizer not loaded. Call load_model() first.")
        
        logger.info(f"Creating expanded vocabulary with {len(new_terms)} new terms...")
        
        # Get current vocabulary
        current_vocab = self.tokenizer.get_vocab()
        vocab_size = len(current_vocab)
        
        # Filter terms that are not already in vocabulary or are fragmented
        terms_to_add = []
        for term in new_terms:
            if term not in current_vocab:
                tokens = self.tokenizer.tokenize(term)
                if len(tokens) > 1:  # Only add if currently fragmented
                    terms_to_add.append(term)
        
        if not terms_to_add:
            logger.info("No new terms needed - all terms already well-represented")
            return
        
        logger.info(f"Adding {len(terms_to_add)} new terms to vocabulary")
        logger.info(f"New terms: {terms_to_add[:10]}...")  # Show first 10
        
        # Create new vocabulary
        new_vocab = current_vocab.copy()
        for i, term in enumerate(terms_to_add):
            new_vocab[term] = vocab_size + i
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save expanded tokenizer configuration
        expanded_config = {
            'original_vocab_size': vocab_size,
            'new_vocab_size': len(new_vocab),
            'added_terms': terms_to_add,
            'model_path': self.model_path,
            'expansion_date': pd.Timestamp.now().isoformat()
        }
        
        with open(output_path / 'expansion_config.json', 'w') as f:
            json.dump(expanded_config, f, indent=2)
        
        # Copy original model files to new directory
        import shutil
        for file_name in os.listdir(self.model_path):
            src = os.path.join(self.model_path, file_name)
            dst = os.path.join(output_path, file_name)
            if os.path.isfile(src):
                shutil.copy2(src, dst)
            elif os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
        
        # Update vocabulary in the copied tokenizer files
        tokenizer_config_path = output_path / 'tokenizer.json'
        if tokenizer_config_path.exists():
            with open(tokenizer_config_path, 'r') as f:
                tokenizer_data = json.load(f)
            
            # Update vocabulary
            tokenizer_data['model']['vocab'] = new_vocab
            
            with open(tokenizer_config_path, 'w') as f:
                json.dump(tokenizer_data, f)
        
        # Update vocab.txt if it exists
        vocab_txt_path = output_path / 'vocab.txt'
        if vocab_txt_path.exists():
            with open(vocab_txt_path, 'a') as f:
                for term in terms_to_add:
                    f.write(f"{term}\n")
        
        logger.info(f"Expanded tokenizer saved to {output_path}")
        logger.info(f"Vocabulary size increased from {vocab_size} to {len(new_vocab)}")
        
        return output_path
    
    def analyze_and_expand(self):
        """Complete workflow: analyze, extract, and expand vocabulary"""
        
        # Load original model
        self.load_model()
        
        # Get priority terms
        priority_terms = self.get_priority_terms()
        
        # Extract terms from data
        data_terms = self.extract_career_terms_from_data()
        frequent_terms = [term for term, count in data_terms.most_common(100) if count > 50]
        
        # Combine all terms
        all_candidate_terms = list(set(priority_terms + frequent_terms))
        
        # Check fragmentation
        logger.info("Analyzing term fragmentation...")
        fragmentation_report = self.check_fragmentation(all_candidate_terms)
        
        # Filter highly fragmented terms
        fragmented_terms = [
            term for term, report in fragmentation_report.items() 
            if report['is_fragmented']
        ]
        
        logger.info(f"Found {len(fragmented_terms)} fragmented terms out of {len(all_candidate_terms)}")
        
        # Show fragmentation analysis
        logger.info("Most fragmented terms:")
        sorted_fragmented = sorted(
            [(term, report) for term, report in fragmentation_report.items() if report['is_fragmented']], 
            key=lambda x: x[1]['fragmentation_score'], 
            reverse=True
        )
        
        for term, report in sorted_fragmented[:10]:
            logger.info(f"  {term}: {report['tokens']} (score: {report['fragmentation_score']:.2f})")
        
        # Create expanded vocabulary
        if fragmented_terms:
            output_path = self.create_expanded_vocabulary(fragmented_terms)
            
            logger.info("Vocabulary expansion completed!")
            logger.info(f"Next steps:")
            logger.info(f"1. Test the expanded model: SentenceTransformer('{output_path}')")
            logger.info(f"2. Retrain with expanded vocabulary if needed")
            logger.info(f"3. Rebuild vector database with new model")
            
            return output_path
        else:
            logger.info("No vocabulary expansion needed - terms are well represented")
            return None

def main():
    """Main function"""
    logger.info("Starting tokenizer vocabulary expansion...")
    
    expander = TokenizerExpander()
    result = expander.analyze_and_expand()
    
    if result:
        logger.info(f"SUCCESS: Expanded tokenizer saved to {result}")
    else:
        logger.info("No expansion needed")

if __name__ == "__main__":
    main()