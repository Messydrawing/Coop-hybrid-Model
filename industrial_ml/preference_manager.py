class PreferenceManager:
    """Store and retrieve user preference weight vectors."""

    def __init__(self):
        self._prefs = {}

    def set_preferences(self, user_id: int, weights: dict) -> None:
        """Set preference weights for a user."""
        self._prefs[user_id] = weights

    def get_preferences(self, user_id: int) -> dict:
        """Get preference weights for a user, return empty dict if missing."""
        return self._prefs.get(user_id, {})

    def update_preferences(self, user_id: int, updates: dict) -> None:
        """Update existing preferences for a user."""
        current = self._prefs.get(user_id, {})
        current.update(updates)
        self._prefs[user_id] = current
