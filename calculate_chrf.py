#!/usr/bin/env python3
"""
Calculate chrF score for translation results
"""

import json
import argparse
from typing import List, Tuple

def load_references(reference_file: str) -> dict:
    """Load reference translations from JSONL file."""
    references = {}
    with open(reference_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            references[data['ipis_id']] = data['target']
    return references

def load_hypotheses(hypothesis_file: str) -> dict:
    """Load generated translations from JSONL file."""
    hypotheses = {}
    with open(hypothesis_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            hypotheses[data['ipis_id']] = data['generated_target']
    return hypotheses

def align_translations(references: dict, hypotheses: dict) -> Tuple[List[str], List[str]]:
    """Align reference and hypothesis translations by ipis_id."""
    ref_list = []
    hyp_list = []
    
    for ipis_id in sorted(references.keys()):
        if ipis_id in hypotheses:
            ref_list.append(references[ipis_id])
            hyp_list.append(hypotheses[ipis_id])
        else:
            print(f"Warning: Missing hypothesis for {ipis_id}")
    
    return ref_list, hyp_list

def main():
    parser = argparse.ArgumentParser(description='Calculate chrF score for translations')
    parser.add_argument('--reference', required=True, help='Reference JSONL file')
    parser.add_argument('--hypothesis', required=True, help='Hypothesis JSONL file')
    args = parser.parse_args()
    
    # Load data
    print(f"Loading references from: {args.reference}")
    references = load_references(args.reference)
    print(f"Loaded {len(references)} references")
    
    print(f"Loading hypotheses from: {args.hypothesis}")
    hypotheses = load_hypotheses(args.hypothesis)
    print(f"Loaded {len(hypotheses)} hypotheses")
    
    # Align translations
    ref_list, hyp_list = align_translations(references, hypotheses)
    print(f"Aligned {len(ref_list)} translation pairs")
    
    if len(ref_list) == 0:
        print("Error: No aligned translation pairs found!")
        return 1
    
    # Calculate chrF using sacrebleu
    try:
        import sacrebleu
        
        # chrF score
        chrf = sacrebleu.corpus_chrf(hyp_list, [ref_list])
        print(f"\n{'='*50}")
        print(f"chrF score: {chrf.score:.2f}")
        print(f"{'='*50}")
        
        # Also calculate BLEU for comparison
        bleu = sacrebleu.corpus_bleu(hyp_list, [ref_list])
        print(f"BLEU score: {bleu.score:.2f}")
        print(f"{'='*50}\n")
        
        # Show some examples
        print("Sample comparisons (first 3):")
        for i in range(min(3, len(ref_list))):
            print(f"\n--- Example {i+1} ---")
            print(f"Reference: {ref_list[i][:200]}...")
            print(f"Hypothesis: {hyp_list[i][:200]}...")
        
    except ImportError:
        print("\nError: sacrebleu not installed. Installing...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'sacrebleu'])
        print("Please run the script again.")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())

