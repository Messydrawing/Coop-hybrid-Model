import os
from dataclasses import dataclass
from typing import List, Dict, Tuple


def load_ratings(file_path: str) -> List[Tuple[int, int, float, int]]:
    """Load ratings from MovieLens ratings.dat file."""
    ratings = []
    with open(file_path, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) != 4:
                continue
            user_id, movie_id, rating, ts = parts
            ratings.append((int(user_id), int(movie_id), float(rating), int(ts)))
    return ratings


def load_users(file_path: str) -> Dict[int, Dict[str, str]]:
    """Load users from MovieLens users.dat file."""
    users = {}
    with open(file_path, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) != 5:
                continue
            user_id, gender, age, occ, zip_code = parts
            users[int(user_id)] = {
                'gender': gender,
                'age': int(age),
                'occupation': occ,
                'zip': zip_code,
            }
    return users


def load_movies(file_path: str) -> Dict[int, Dict[str, str]]:
    """Load movies from MovieLens movies.dat file."""
    movies = {}
    with open(file_path, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) != 3:
                continue
            movie_id, title, genres = parts
            movies[int(movie_id)] = {
                'title': title,
                'genres': genres.split('|') if genres else [],
            }
    return movies


def load_dataset(ratings_path: str, users_path: str, movies_path: str) -> Tuple[List[Tuple[int, int, float, int]], Dict[int, Dict[str, str]], Dict[int, Dict[str, str]]]:
    """Load ratings, users and movies from MovieLens-1M dataset."""
    ratings = load_ratings(ratings_path)
    users = load_users(users_path)
    movies = load_movies(movies_path)
    return ratings, users, movies


@dataclass
class ML1MDataLoader:
    """Convenience wrapper to load MovieLens 1M data."""
    root: str

    def load(self):
        ratings_path = os.path.join(self.root, 'ratings.dat')
        users_path = os.path.join(self.root, 'users.dat')
        movies_path = os.path.join(self.root, 'movies.dat')
        return load_dataset(ratings_path, users_path, movies_path)
