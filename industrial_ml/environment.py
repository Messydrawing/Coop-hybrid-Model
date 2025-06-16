from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from industrial_ml.preference_manager import PreferenceManager


@dataclass
class RecommendationEnvironment:
    """Simple environment encapsulating user interaction."""

    train: Dict[int, List[Tuple[int, int, float, int]]]
    test: Dict[int, List[Tuple[int, int, float, int]]]
    movies: Dict[int, Dict]
    debug: bool = False
    pref_manager: PreferenceManager | None = None
    _popularity: Dict[int, int] | None = None

    # --- basic dataset access ---
    def get_user_history(self, user_id: int):
        """Return interaction list for ``user_id``."""
        return self.train.get(user_id, [])

    def _compute_popularity(self) -> Dict[int, int]:
        from collections import Counter
        c = Counter()
        for items in self.train.values():
            for _, m, _, _ in items:
                c[m] += 1
        return c

    # ======== Interactive RL interface ========
    _current_user: Optional[int] = None
    _index: int = 0
    _current_history: List[Tuple[int, int, float, int]] | None = None
    _current_prefs: dict | None = None

    def reset(self, user_id: int):
        """Reset environment for new episode and return initial state."""
        self._current_user = user_id
        self._index = 0
        self._current_history = self.get_user_history(user_id)
        if self._popularity is None:
            self._popularity = self._compute_popularity()
        self._current_prefs = (
            self.pref_manager.get_preferences(user_id) if self.pref_manager else {}
        )
        if not self._current_history:
            return None
        movie_id = self._current_history[0][1]
        return {"movie_id": movie_id}

    def step(self, action: int):
        """Take action (0=skip, 1=recommend) and return transition."""
        if self._current_history is None or self._index >= len(self._current_history):
            return None, (0.0, 0.0), True, {}
        _, movie_id, rating, _ = self._current_history[self._index]
        rating_reward = rating if action == 1 else 0.0
        pop = self._popularity.get(movie_id, 1) if self._popularity else 1
        novelty_reward = 1.0 / (1 + pop) if action == 1 else 0.0
        self._index += 1
        done = self._index >= len(self._current_history)
        next_state = None
        if not done:
            next_movie = self._current_history[self._index][1]
            next_state = {"movie_id": next_movie}
        return next_state, (rating_reward, novelty_reward), done, {}

    def simulate_interaction(self, user_id: int, model) -> None:
        """Iterate through user's history allowing model to learn."""
        history = self.get_user_history(user_id)
        prefs = self.pref_manager.get_preferences(user_id) if self.pref_manager else {}
        for u, m, r, t in history:
            model.observe(u, m, r, prefs)

    def recommend(self, user_id: int, model, top_k: int = 10):
        return model.recommend(user_id, top_k)

    def run_experiment(self, user_id: int, model):
        if hasattr(model, 'train_user'):
            if self.pref_manager is not None:
                model.train_user(user_id, self, self.pref_manager)
            else:
                model.train_user(user_id, self)
        recs = self.recommend(user_id, model)
        truth = {m for _, m, r, _ in self.test.get(user_id, []) if r >= 4}
        if self.debug:
            print(f"[Debug    ] User {user_id:>4} | Sample recommendations vs truth")
            for m in recs[:5]:
                status = 'hit' if m in truth else 'miss'
                print(f"[Debug    ]   {m} -> {status}")
        return user_id, recs, truth
