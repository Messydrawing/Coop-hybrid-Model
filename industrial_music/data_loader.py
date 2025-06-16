from dataclasses import dataclass
from typing import Dict, List, Tuple
import os


def _load_artists(path: str) -> Dict[int, Dict]:
    artists = {}
    with open(path, 'r', encoding='utf-8') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            aid = int(parts[0])
            name = parts[1]
            artists[aid] = {'name': name, 'genres': []}
    return artists


def _load_tags(path: str) -> Dict[int, str]:
    tags = {}
    # tags.dat contains Latin-1 encoded characters, so we use latin1 encoding
    # instead of utf-8 to avoid UnicodeDecodeError
    with open(path, 'r', encoding='latin1') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                tags[int(parts[0])] = parts[1]
    return tags


def _load_artist_tags(path: str) -> Dict[int, List[int]]:
    mapping = {}
    with open(path, 'r', encoding='utf-8') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                uid, aid, tid = int(parts[0]), int(parts[1]), int(parts[2])
                mapping.setdefault(aid, set()).add(tid)
    return {k: list(v) for k, v in mapping.items()}


def _load_interactions(path: str) -> List[Tuple[int, int, float, int]]:
    interactions = []
    with open(path, 'r', encoding='utf-8') as f:
        next(f)
        ts = 0
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                u = int(parts[0])
                a = int(parts[1])
                w = float(parts[2])
                interactions.append((u, a, w, ts))
                ts += 1
    return interactions


@dataclass
class LastFMDataLoader:
    root: str

    def load(self):
        artists_path = os.path.join(self.root, 'artists.dat')
        tags_path = os.path.join(self.root, 'tags.dat')
        tagged_path = os.path.join(self.root, 'user_taggedartists.dat')
        interactions_path = os.path.join(self.root, 'user_artists.dat')

        artists = _load_artists(artists_path)
        tag_map = _load_tags(tags_path)
        art_tags = _load_artist_tags(tagged_path)
        for aid, tlist in art_tags.items():
            names = [tag_map.get(t, str(t)) for t in tlist]
            if aid in artists:
                artists[aid]['genres'] = names
        interactions = _load_interactions(interactions_path)
        users = {}
        return interactions, users, artists
