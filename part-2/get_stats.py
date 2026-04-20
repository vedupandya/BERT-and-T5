import os
import torch
from transformers import T5TokenizerFast
# Import your provided functions
from load_data import load_lines, get_schema_prefix

def get_exact_stats():
    # 1. Initialize Tokenizer (same as in your T5Dataset class)
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    data_folder = 'data'
    splits = ['train', 'dev', 'test']
    
    # 2. Get the specific prefix used in preprocessing
    prefix = get_schema_prefix(data_folder)
    
    print("="*60)
    print("TABLE 1: BEFORE PREPROCESSING (Raw Data Token Counts)")
    print("="*60)
    print(f"{'Split':<10} | {'Count':<8} | {'NL Max':<8} | {'NL Avg':<8} | {'SQL Max':<8} | {'SQL Avg':<8}")
    print("-" * 60)

    for split in splits:
        nl_lines = load_lines(os.path.join(data_folder, f'{split}.nl'))
        sql_path = os.path.join(data_folder, f'{split}.sql')
        
        # Tokenize raw NL without prefix
        nl_tokens = [len(tokenizer.encode(line, add_special_tokens=True)) for line in nl_lines]
        nl_max, nl_avg = max(nl_tokens), sum(nl_tokens)/len(nl_tokens)
        
        sql_max, sql_avg = "N/A", "N/A"
        if os.path.exists(sql_path):
            sql_lines = load_lines(sql_path)
            sql_tokens = [len(tokenizer.encode(line, add_special_tokens=True)) for line in sql_lines]
            sql_max = max(sql_tokens)
            sql_avg = f"{sum(sql_tokens)/len(sql_tokens):.2f}"
            
        print(f"{split.upper():<10} | {len(nl_lines):<8} | {nl_max:<8} | {nl_avg:<8.2f} | {sql_max:<8} | {sql_avg:<8}")

    print("\n" + "="*60)
    print("TABLE 2: AFTER PREPROCESSING (Prefix + Schema Token Counts)")
    print("="*60)
    print(f"{'Split':<10} | {'Src Max':<8} | {'Src Avg':<8} | {'Tgt Max':<8} | {'Tgt Avg':<8}")
    print("-" * 60)

    for split in splits:
        nl_lines = load_lines(os.path.join(data_folder, f'{split}.nl'))
        sql_path = os.path.join(data_folder, f'{split}.sql')

        # Tokenize with Prefix + Schema
        src_tokens = [len(tokenizer.encode(prefix + line, add_special_tokens=True)) for line in nl_lines]
        src_max, src_avg = max(src_tokens), sum(src_tokens)/len(src_tokens)
        
        tgt_max, tgt_avg = "N/A", "N/A"
        if os.path.exists(sql_path):
            sql_lines = load_lines(sql_path)
            # Targets in T5 include the EOS token but exclude BOS in length calc here
            tgt_tokens = [len(tokenizer.encode(line, add_special_tokens=True)) for line in sql_lines]
            tgt_max = max(tgt_tokens)
            tgt_avg = f"{sum(tgt_tokens)/len(tgt_tokens):.2f}"

        print(f"{split.upper():<10} | {src_max:<8} | {src_avg:<8.2f} | {tgt_max:<8} | {tgt_avg:<8}")

    print(f"\nTokenizer Vocab Size: {len(tokenizer)}")
    print("="*60)
from collections import Counter
import os
from load_data import load_lines

def get_vocab_stats():
    data_folder = 'data'
    # We usually look at the Training set to define the "known" vocabulary
    nl_lines = load_lines(os.path.join(data_folder, 'train.nl'))
    sql_lines = load_lines(os.path.join(data_folder, 'train.sql'))

    # Simple whitespace tokenization to get unique "words"
    nl_vocab = Counter()
    for line in nl_lines:
        nl_vocab.update(line.lower().split())

    sql_vocab = Counter()
    for line in sql_lines:
        sql_vocab.update(line.split())

    print(f"NL Unique Vocabulary Size (Train): {len(nl_vocab)}")
    print(f"SQL Unique Vocabulary Size (Train): {len(sql_vocab)}")
    
    # Optional: Print most common to verify
    print(f"Top 5 NL: {nl_vocab.most_common(5)}")
    print(f"Top 5 SQL: {sql_vocab.most_common(5)}")

get_vocab_stats()
if __name__ == "__main__":
    get_exact_stats()
    get_vocab_stats()