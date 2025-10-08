"""
from typing import List, Callable, Union
import os
import random
import numpy as np
from multiprocessing import Pool
from time import time
from datetime import timedelta

import nltk
from nltk.translate.bleu_score import SmoothingFunction

from fast_bleu import BLEU

class SelfBleuReward(object):

    def __init__(self,
                 grams: List[int] = [3, 4, 6],
                 sample_size: int = -1,
                 tokenizer: Callable = nltk.word_tokenize,
                 num_workers: int = 1) -> None:
        print("BLEU sample size: ", sample_size)
        self.references = []
        self.grams = grams
        self.sample_size = sample_size
        self.tokenizer = tokenizer
        self.num_workers = num_workers # TODO
        self.time_last_run = time()
        self.init_time = self.time_last_run

        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab')

    def append_reference(self, ref: Union[str, List[str]]):
        if isinstance(ref, list):
            self.references += list(map(self.tokenizer, ref))
        else:
            self.references.append(self.tokenizer(ref))

    def __call__(self, hypotheses: List[str]):
        start_time = time()
        weights = {f"{n}-gram": ([1. / n] * n) for n in self.grams}
        if self.sample_size > 0:
            sample_size = min(len(self.references), self.sample_size)
            bleu = BLEU(random.sample(self.references, k=sample_size), weights)
        else:
            bleu = BLEU(self.references, weights)
        tokenized_hypotheses = list(map(self.tokenizer, hypotheses))
        scores = list(bleu.get_score(tokenized_hypotheses).values())
        stop_time = time()
        #len(tokenized_hypotheses)==2
        curr = timedelta(seconds=int(time() - self.init_time))
        print(f"[{curr}] {len(self.references)=}, {start_time-self.time_last_run=}, {stop_time-start_time=}")
        self.time_last_run = time()
        return np.asarray(scores).mean(axis=0)

"""
from typing import List, Callable, Union
import os
import random
import numpy as np
from multiprocessing import Pool
from time import time
from datetime import timedelta

import nltk
from nltk.translate.bleu_score import SmoothingFunction

from fast_bleu import BLEU
    
class SelfBleuReward(object):

    def __init__(self, 
                 grams: List[int] = [3, 4, 6], 
                 sample_size: int = -1,
                 tokenizer: Callable = nltk.word_tokenize,) -> None:
        print("BLEU sample size: ", sample_size)
        self.grams = grams
        self.sample_size = sample_size
        self.tokenizer = tokenizer
        self.time_last_run = time()
        self.init_time = self.time_last_run
        
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab')

        self.weights = {f"{n}-gram": ([1. / n] * n) for n in self.grams}
        if self.sample_size > 0:
            print("Warning: sample_size > 0 is not optimized. A new BLEU object will be created on each call.")
            self.references = []
            self.bleu = None
        else:
            # Initialize BLEU with no references, we will append them incrementally
            self.bleu = BLEU([], self.weights)
            # In the optimized version, the C++ object holds the references, 
            # so we don't need to keep a separate list in Python.
            # We will use a counter for the number of references.
            self.num_references = 0

    def append_reference(self, ref: Union[str, List[str]]):
        #s = time()
        if self.sample_size > 0:
            if isinstance(ref, list):
                self.references += list(map(self.tokenizer, ref))
            else:
                self.references.append(self.tokenizer(ref))
        else:
            if isinstance(ref, list):
                for r in ref:
                    self.bleu.append_reference(self.tokenizer(r))
                    self.num_references += 1
            else:
                self.bleu.append_reference(self.tokenizer(ref))
                self.num_references += 1
        #t = time()-s
        #print(ref, "append_reference", len(ref), len(ref[0]), t, flush=True)

    def __call__(self, hypotheses: List[str]):
        start_time = time()

        # HACK: to avoid segfaults lol, ideally this should be fixed in the library
        #if self.num_references <= 0:
        #    return np.asarray([0.0]*len(hypotheses), dtype=np.float32)
        
        if self.sample_size > 0:
            sample_size = min(len(self.references), self.sample_size)
            bleu = BLEU(random.sample(self.references, k=sample_size), self.weights)
        else:
            bleu = self.bleu
            
        load_time = time()
        tokenized_hypotheses = list(map(self.tokenizer, hypotheses))
        scores = list(bleu.get_score(tokenized_hypotheses).values())
        stop_time = round(time()-load_time,4)
        load_time = round(load_time-start_time,4)
        
        num_refs = len(self.references) if self.sample_size > 0 else self.num_references
        curr = timedelta(seconds=int(time() - self.init_time))
        print(f"[{curr}] checked bleu, num_refs={num_refs}, {start_time-self.time_last_run=}, {load_time=}, {stop_time=}")
        self.time_last_run = time()
        return np.asarray(scores, dtype=np.float32).mean(axis=0)

# --- Example Usage ---
if __name__ == '__main__':
    references = [
        "The cat sat on the mat. A feline was resting on the rug. On the mat, a cat was sitting."
    ] * 90000
    hypotheses = [
        "The cat is on the mat.",
        "A cat sat on the mat.",
    ]
    
    print(f"Calculating BLEU for {len(hypotheses)} hypotheses.")

    bleu_reward_seq = SelfBleuReward(grams=[2, 4])
    bleu_reward_seq.append_reference(references)
    sequential_scores = bleu_reward_seq(hypotheses)
    print(sequential_scores.dtype)
    print(f"Sequential Scores (2-gram, 4-gram): {sequential_scores}")
    bleu_reward_seq.append_reference(references)
    sequential_scores = bleu_reward_seq(hypotheses)
    print(f"Sequential Scores (2-gram, 4-gram): {sequential_scores}")
