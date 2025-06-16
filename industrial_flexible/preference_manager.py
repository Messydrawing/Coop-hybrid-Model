class PreferenceManager:
    """Manage preference weight vectors for flexible job shop optimisation."""

    def __init__(self):
        self._current = None
        self._history = []

    def get_preferences(self):
        """Return the currently active weight vector."""
        return self._current

    def set_preferences(self, weights):
        """Set a new weight vector, storing the previous one."""
        if self._current is not None and self._current != tuple(weights):
            self._history.append(self._current)
        self._current = tuple(weights)

    def update_preferences(self, weights):
        """Update weights only if they differ from the current ones."""
        if tuple(weights) != self._current:
            self.set_preferences(weights)
            return True
        return False

    def get_history(self):
        """Return list of past weight vectors."""
        return list(self._history)
