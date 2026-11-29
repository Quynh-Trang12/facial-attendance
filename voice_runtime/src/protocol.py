"""Speaker-disjoint splitting and bounded verification protocols."""

import random
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate, combinations

import numpy as np


@dataclass(frozen=True)
class Pair:
    left: str
    right: str
    label: int


@dataclass(frozen=True)
class Trial:
    speaker: str
    claimed: str
    query: str
    references: tuple[str, ...]
    label: int


def by_field(records, field):
    groups = defaultdict(list)
    for record in sorted(records, key=lambda item: item["id"]):
        groups[record[field]].append(record)
    return dict(sorted(groups.items()))


def split_speakers(records, seed, train_fraction=0.6, validation_fraction=0.2):
    speakers = sorted({record["speaker"] for record in records})
    random.Random(seed).shuffle(speakers)
    end_train = round(len(speakers) * train_fraction)
    end_validation = end_train + round(len(speakers) * validation_fraction)
    groups = {
        "train": sorted(speakers[:end_train]),
        "validation": sorted(speakers[end_train:end_validation]),
        "test": sorted(speakers[end_validation:]),
    }
    if min(map(len, groups.values())) < 2:
        raise ValueError("Each split needs at least two speakers.")
    owners = {speaker: split for split, ids in groups.items() for speaker in ids}
    splits = {name: [] for name in groups}
    for record in sorted(records, key=lambda item: item["id"]):
        splits[owners[record["speaker"]]].append(record)
    return groups, splits


def sample_blocks(blocks, count, rng):
    """Sample global ranks across Cartesian products or triangular same-group blocks."""
    if not blocks or not count:
        return []
    sizes = [len(left) * len(right) if right is not None else len(left) * (len(left) - 1) // 2
             for left, right in blocks]
    ends = list(accumulate(sizes))
    sampled = []
    for rank in rng.sample(range(ends[-1]), min(count, ends[-1])):
        group = bisect_right(ends, rank)
        index = rank - (ends[group - 1] if group else 0)
        left, right = blocks[group]
        if right is None:
            size = len(left)
            starts = [row * (2 * size - row - 1) // 2 for row in range(size)]
            first = bisect_right(starts, index) - 1
            second = first + 1 + index - starts[first]
            ids = (left[first]["id"], left[second]["id"])
        else:
            first, second = divmod(index, len(right))
            ids = (left[first]["id"], right[second]["id"])
        sampled.append(tuple(sorted(ids)))
    return sampled


def sample_pairs(records, per_speaker, seed):
    rng = random.Random(seed)
    speakers = by_field(records, "speaker")
    positives = []
    for group in speakers.values():
        chapters = list(by_field(group, "chapter").values())
        positives.extend(sample_blocks(list(combinations(chapters, 2)), per_speaker, rng))
        sampled_cross = min(per_speaker, sum(len(a) * len(b) for a, b in combinations(chapters, 2)))
        positives.extend(sample_blocks([(chapter, None) for chapter in chapters],
                                       per_speaker - sampled_cross, rng))
    dyads = list(combinations(speakers.values(), 2))
    rng.shuffle(dyads)
    quotas = [0] * len(dyads)
    remaining = len(positives)
    while remaining:
        round_size = remaining
        for index, (left, right) in enumerate(dyads):
            if quotas[index] < len(left) * len(right):
                quotas[index] += 1
                remaining -= 1
                if not remaining:
                    break
        if remaining == round_size:
            raise ValueError("Insufficient different-speaker pairs to balance the classes.")
    negatives = [pair for dyad, quota in zip(dyads, quotas)
                 for pair in sample_blocks([dyad], quota, rng)]
    if not positives:
        raise ValueError("No same-speaker pairs available.")
    pairs = [Pair(*ids, 1) for ids in positives] + [Pair(*ids, 0) for ids in negatives]
    rng.shuffle(pairs)
    return pairs


def make_trials(records, reference_count, query_count, seed):
    """Reuse one enrollment per speaker; balance genuine and impostor claims."""
    rng = random.Random(seed)
    speakers = by_field(records, "speaker")
    if len(speakers) < 2:
        raise ValueError("At least two verification identities are required.")
    ids = list(speakers)
    rng.shuffle(ids)
    enrollment, queries = {}, {}
    for speaker in ids:
        group = speakers[speaker]
        chapters = list(by_field(group, "chapter").values())
        rng.shuffle(chapters)
        if len(group) < reference_count + 1:
            raise ValueError(f"Speaker {speaker} has too few independent recordings.")
        eligible = [chapter for chapter in chapters if len(chapter) >= reference_count]
        pool = max(eligible, key=lambda chapter: min(len(group) - len(chapter), query_count)) if eligible else group
        refs = rng.sample(pool, reference_count)
        observed_ids = {record["id"] for record in refs}
        observed_chapters = {record["chapter"] for record in refs}
        cross, same = [], []
        for record in group:
            if record["id"] not in observed_ids:
                (same if record["chapter"] in observed_chapters else cross).append(record["id"])
        rng.shuffle(cross)
        rng.shuffle(same)
        enrollment[speaker] = tuple(record["id"] for record in refs)
        queries[speaker] = cross + same
    count = min(query_count, *(len(group) for group in queries.values()))
    offsets = list(range(1, len(ids)))
    rng.shuffle(offsets)
    trials = []
    for index, speaker in enumerate(ids):
        for number, query in enumerate(queries[speaker][:count]):
            impostor = ids[(index + offsets[number % len(offsets)]) % len(ids)]
            trials.append(Trial(speaker, speaker, query, enrollment[speaker], 1))
            trials.append(Trial(speaker, impostor, query, enrollment[impostor], 0))
    return trials


def pair_features(left, right):
    return np.abs(np.asarray(left) - np.asarray(right))


def pair_arrays(pairs, features):
    return (
        np.stack([pair_features(features[pair.left], features[pair.right]) for pair in pairs]),
        np.array([pair.label for pair in pairs]),
    )


def trial_arrays(trials, features):
    return (
        np.stack([
            pair_features(features[trial.query], np.stack([features[ref] for ref in trial.references]))
            for trial in trials
        ]),
        np.array([trial.label for trial in trials]),
    )


def aggregate_scores(scores):
    return np.mean(scores, axis=-1)


def score_trials(model, vectors):
    trials, refs, width = vectors.shape
    scores = model.decision_function(vectors.reshape(trials * refs, width))
    return aggregate_scores(scores.reshape(trials, refs))
