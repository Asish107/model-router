import time
from typing import Dict, List, Any, Optional
import config


class SessionManager:
    """Manages in-memory conversation histories for multi-turn chat sessions."""

    def __init__(self, max_history: int = config.MAX_SESSION_HISTORY):
        self.max_history = max_history
        # session_id -> {"history": list, "last_active": timestamp}
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """Retrieve conversation history for a session."""
        if session_id not in self.sessions:
            return []
        self.sessions[session_id]["last_active"] = time.time()
        return list(self.sessions[session_id]["history"])

    def add_message(self, session_id: str, role: str, content: str):
        """Append a message (user or assistant) to session history."""
        if session_id not in self.sessions:
            self.sessions[session_id] = {"history": [], "last_active": time.time()}

        session = self.sessions[session_id]
        session["history"].append({"role": role, "content": content})
        session["last_active"] = time.time()

        # Enforce max history length (prune oldest messages keeping paired turns if needed)
        if len(session["history"]) > self.max_history:
            session["history"] = session["history"][-self.max_history:]

    def clear_session(self, session_id: str) -> bool:
        """Delete a session's history."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            return True
        return False

    def get_active_count(self) -> int:
        """Returns number of active sessions."""
        return len(self.sessions)
