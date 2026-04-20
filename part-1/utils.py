import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.



def custom_transform(example):
    kb_map = {
        'q': 'wa', 'w': 'qeas', 'e': 'wrsd', 'r': 'etdf', 't': 'ryfg', 'y': 'tugh', 'u': 'yijh', 'i': 'uokj', 'o': 'ilpk', 'p': 'ol',
        'a': 'qwsz', 's': 'wedxzqa', 'd': 'erfcxs', 'f': 'rtgvcd', 'g': 'tyhbvf', 'h': 'yujnbg', 'j': 'uikmnh', 'k': 'iolmj', 'l': 'opk',
        'z': 'asx', 'x': 'zsdc', 'c': 'xdfv', 'v': 'cfgb', 'b': 'vghn', 'n': 'bhjm', 'm': 'njk'
    }
    
    text = example["text"]
    words = word_tokenize(text)
    transformed_words = []
    
    for word in words:
        rand_val = random.random()
        
        # Keyboard Typo (25% chance)
        if len(word) >= 3 and rand_val < 0.25:
            word_list = list(word.lower())
            idx = random.randint(1, len(word_list) - 1) # not changing first letter to make it more human readable
            char = word_list[idx]
            if char in kb_map:
                word_list[idx] = random.choice(kb_map[char])
                transformed_words.append("".join(word_list))
            else:
                transformed_words.append(word)
            
        else:
            transformed_words.append(word)
            
    # Detokenize back into a natural string
    example["text"] = TreebankWordDetokenizer().detokenize(transformed_words)
    return example
