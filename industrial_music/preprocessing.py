from typing import Dict, List, Tuple
import random


def encode_ids(ratings: List[Tuple[int, int, float, int]],
               users: Dict[int, Dict],
               artists: Dict[int, Dict]):
    """Encode raw ids to contiguous integer indices.

    The LastFM dataset shipped with this project does not include a dedicated
    ``users.dat`` file.  When ``users`` is empty we derive the mapping directly
    from the user ids present in ``ratings`` so the rest of the pipeline works
    as expected.
    """

    if users:
        user_ids = sorted(users.keys())
    else:
        user_ids = sorted({r[0] for r in ratings})
    user_mapping = {u: i for i, u in enumerate(user_ids)}

    if artists:
        artist_ids = sorted(artists.keys())
    else:
        artist_ids = sorted({r[1] for r in ratings})
    artist_mapping = {m: i for i, m in enumerate(artist_ids)}

    encoded = []
    for u, m, r, t in ratings:
        if u in user_mapping and m in artist_mapping:
            encoded.append((user_mapping[u], artist_mapping[m], r, t))

    users_enc = {user_mapping[u]: info for u, info in users.items()}
    artists_enc = {artist_mapping[m]: info for m, info in artists.items()}

    return encoded, users_enc, artists_enc, user_mapping, artist_mapping


def filter_data(ratings: List[Tuple[int, int, float, int]], min_ratings: int = 5):
    from collections import Counter
    counts = Counter([r[0] for r in ratings])
    keep = {u for u, c in counts.items() if c >= min_ratings}
    return [r for r in ratings if r[0] in keep]


def split_train_test(ratings: List[Tuple[int, int, float, int]], test_ratio: float = 0.2):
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

