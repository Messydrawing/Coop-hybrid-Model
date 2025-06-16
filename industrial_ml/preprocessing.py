from typing import Dict, List, Tuple
import random


def encode_ids(ratings: List[Tuple[int, int, float, int]],
               users: Dict[int, Dict],
               movies: Dict[int, Dict]):
    """Encode raw ids to contiguous indices.

    Returns encoded ratings along with user/movie mappings and
    re-indexed metadata dictionaries.
    """
    user_mapping = {u: i for i, u in enumerate(sorted(users.keys()))}
    movie_mapping = {m: i for i, m in enumerate(sorted(movies.keys()))}
    encoded = []
    for u, m, r, t in ratings:
        if u in user_mapping and m in movie_mapping:
            encoded.append((user_mapping[u], movie_mapping[m], r, t))
    users_enc = {user_mapping[u]: info for u, info in users.items()}
    movies_enc = {movie_mapping[m]: info for m, info in movies.items()}
    return encoded, users_enc, movies_enc, user_mapping, movie_mapping


def filter_data(ratings: List[Tuple[int, int, float, int]], min_ratings: int = 5):
    """Filter users with few ratings."""
    from collections import Counter
    counts = Counter([r[0] for r in ratings])
    keep = {u for u, c in counts.items() if c >= min_ratings}
    return [r for r in ratings if r[0] in keep]


def split_train_test(ratings: List[Tuple[int, int, float, int]],
                     test_ratio: float = 0.2):
    """Split ratings by user into train/test sets."""
    from collections import defaultdict
    user_ratings = defaultdict(list)
    for r in ratings:
        user_ratings[r[0]].append(r)
    train, test = {}, {}
    for u, items in user_ratings.items():
        items.sort(key=lambda x: x[3])
        split = int(len(items) * (1 - test_ratio))
        train[u] = items[:split]
        test[u] = items[split:]
    return train, test


def normalize_ratings(ratings: List[Tuple[int, int, float, int]]):
    """Normalize rating scores to [0,1]."""
    normalized = []
    for u, m, r, t in ratings:
        normalized.append((u, m, r / 5.0, t))
    return normalized
