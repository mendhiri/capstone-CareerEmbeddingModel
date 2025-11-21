"""
Analyze tokenizer for career vocabulary
"""

from sentence_transformers import SentenceTransformer
import pandas as pd
from collections import Counter
import re

def main():
    # Load model and check tokenizer
    model = SentenceTransformer('models/career-embedding')
    tokenizer = model._modules['0'].tokenizer

    print('=== TOKENIZER ANALYSIS ===')
    print(f'📊 Vocab size: {len(tokenizer.get_vocab())}')
    print(f'📏 Max length: {tokenizer.model_max_length}')
    print(f'🔧 Type: {type(tokenizer).__name__}')
    print()

    # Test career-specific terms
    career_terms = [
        'React', 'Vue.js', 'FastAPI', 'PostgreSQL', 'DevOps', 
        'Machine Learning', 'Kubernetes', 'віддалено', 'Київ', 
        'Senior', 'Junior', 'Django', 'Flask', 'TensorFlow',
        'TypeScript', 'Node.js', 'MongoDB', 'AWS', 'Azure'
    ]

    print('=== CAREER TERMS TOKENIZATION ===')
    fragmented_terms = []
    
    for term in career_terms:
        tokens = tokenizer.tokenize(term)
        token_ids = tokenizer.encode(term, add_special_tokens=False)
        
        # Check if term is fragmented (more than 1-2 tokens for single word)
        is_fragmented = len(tokens) > 2 if '.' not in term else len(tokens) > 3
        
        status = "🔴 FRAGMENTED" if is_fragmented else "✅ OK"
        print(f'"{term}": {tokens} ({len(tokens)} tokens) {status}')
        
        if is_fragmented:
            fragmented_terms.append(term)
    
    print(f'\n=== SUMMARY ===')
    print(f'Total tested: {len(career_terms)}')
    print(f'Fragmented: {len(fragmented_terms)}')
    print(f'Fragmentation rate: {len(fragmented_terms)/len(career_terms)*100:.1f}%')
    
    if fragmented_terms:
        print(f'\n🔴 Highly fragmented terms: {fragmented_terms}')
        
        print('\n=== RECOMMENDATION ===')
        if len(fragmented_terms) / len(career_terms) > 0.3:
            print('🟡 MODERATE need for vocabulary expansion')
            print('   - Consider adding domain-specific tokens')
            print('   - Will improve embedding quality')
        else:
            print('🟢 TOKENIZER IS SUFFICIENT')
            print('   - Current fine-tuned model handles terms well')
            print('   - Vocabulary expansion not critical')
    else:
        print('🟢 All terms tokenized efficiently!')

if __name__ == "__main__":
    main()