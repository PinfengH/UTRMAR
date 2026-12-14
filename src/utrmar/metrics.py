"""Paper sequence metrics, including the original singleton-length fallback."""
from collections import Counter, defaultdict
from itertools import product
import numpy as np


def kmer_frequencies(sequences, k=4):
    counts = Counter(seq[i:i+k] for seq in sequences for i in range(len(seq)-k+1))
    vector = np.array([counts[''.join(p)] for p in product('AUGC', repeat=k)], dtype=float)
    if vector.sum() == 0:
        raise ValueError(f"No {k}-mer windows in input")
    return vector / vector.sum()


def kmer_correlation(sequences, reference, k=4):
    a, b = kmer_frequencies(sequences, k), kmer_frequencies(reference, k)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else float('nan')


def edit_distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def nearest_distances(sequences, reference=None):
    """Hamming / length. Diversity excludes self, not identical copies.

    Like the original evaluator, diversity for singleton length groups falls
    back to normalized edit distance. Novelty with no matching length is NaN.
    """
    within = reference is None
    refs = sequences if within else reference
    groups = defaultdict(list)
    for j, seq in enumerate(refs):
        groups[len(seq)].append((j, seq))
    result = []
    for i, seq in enumerate(sequences):
        candidates = [s for j, s in groups[len(seq)] if not within or j != i]
        if candidates:
            x = np.frombuffer(seq.encode(), dtype=np.uint8)
            y = np.array([list(s.encode()) for s in candidates], dtype=np.uint8)
            result.append(float(np.mean(y != x, axis=1).min()))
        elif within and len(refs) > 1:
            result.append(min(edit_distance(seq, s)/max(len(seq), len(s)) for j, s in enumerate(refs) if j != i))
        else:
            result.append(float('nan'))
    return np.array(result)


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else None
