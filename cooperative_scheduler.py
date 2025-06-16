"""Cooperative scheduler coordinating RL and GA modules."""

from __future__ import annotations

from typing import Any, Dict

from industrial_ml.preference_manager import PreferenceManager


class CooperativeScheduler:
    """Synchronize RL and GA modules according to user preferences."""

    def __init__(self, pref_manager: PreferenceManager) -> None:
        self.pref_manager = pref_manager
        self.rl_module: Any | None = None
        self.ga_module: Any | None = None
        self._cache: Dict[int, Dict] = {}

    def register_rl_module(self, module: Any) -> None:
        """Register a reinforcement learning component."""
        self.rl_module = module

    def register_ga_module(self, module: Any) -> None:
        """Register a genetic algorithm component."""
        self.ga_module = module

    def synchronize_preferences(self, user_id: int) -> None:
        """Update modules when the user's preferences change."""
        prefs = self.pref_manager.get_preferences(user_id)
        if prefs != self._cache.get(user_id):
            self._cache[user_id] = dict(prefs)
            if self.rl_module and hasattr(self.rl_module, "update_weights"):
                self.rl_module.update_weights(prefs)
            if self.ga_module is not None and hasattr(self.ga_module, "weights"):
                self.ga_module.weights = prefs

    def synchronize_population(self, population: list[Any]) -> None:
        """Share the current population with both modules."""
        if self.ga_module is not None:
            setattr(self.ga_module, "population", list(population))
        if self.rl_module and hasattr(self.rl_module, "set_population"):
            self.rl_module.set_population(list(population))

    def step(self, user_id: int, population: list[Any]) -> None:
        """Convenience wrapper to sync both preferences and population."""
        self.synchronize_preferences(user_id)
        self.synchronize_population(population)
