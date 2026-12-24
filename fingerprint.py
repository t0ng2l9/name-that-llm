"""Name That LLM: stylometric fingerprinting of model-generated text.
Features: sentence-length stats, lexical diversity, punctuation and
markdown habits, hedge/connective word rates. Nearest-centroid
classifier over labelled samples per model; report ranked guesses
with distances so low-confidence calls are visible.
"""
import math, re, statistics
from collections import Counter, defaultdict

HEDGES = {'however', 'moreover', 'furthermore', 'notably', 'overall', 'delve', 'crucial'}

def features(text):
    words = re.findall(r"[A-Za-z']+", text.lower())
    sents = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    lens = [len(s.split()) for s in sents] or [0]
    n = max(len(words), 1)
    return [
        statistics.mean(lens), statistics.pstdev(lens) if len(lens) > 1 else 0,
        len(set(words)) / n, sum(len(w) for w in words) / n,
        text.count(',') / n * 100, text.count('—') / n * 100,
        text.count('**') / n * 100, text.count('- ') / n * 100,
        sum(w in HEDGES for w in words) / n * 100,
        text.count('!') / n * 100, text.count('?') / n * 100,
    ]

class Fingerprinter:
    def __init__(self):
        self.centroids = {}
    def fit(self, samples):
        by_model = defaultdict(list)
        for model, text in samples:
            by_model[model].append(features(text))
        for model, rows in by_model.items():
            self.centroids[model] = [statistics.mean(c) for c in zip(*rows)]
        return self
    def rank(self, text):
        f = features(text)
        scored = [(m, math.dist(f, c)) for m, c in self.centroids.items()]
        return sorted(scored, key=lambda kv: kv[1])
    def predict(self, text):
        ranked = self.rank(text)
        return ranked[0][0] if ranked else None

if __name__ == '__main__':
    demo = [('model-a', 'Short. Punchy! Very short sentences here. Yes.'),
            ('model-b', 'However, this considerably longer and more elaborate sentence, moreover, unfolds gradually — with asides.')]
    fp = Fingerprinter().fit(demo)
    print(fp.rank('Short one. Another short one!'))
