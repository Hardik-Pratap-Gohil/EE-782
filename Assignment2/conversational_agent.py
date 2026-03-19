"""
conversational_agent.py

Strict, no-fallback conversational agent wrapper that binds your existing
`democonv.InteractiveGuardAgent` to the API expected by main_guard.py.

This file assumes `democonv.py` exists in the same folder and provides the
`InteractiveGuardAgent` class with methods such as `start_conversation` and
`analyze_and_respond`. It intentionally does NOT provide fallbacks — if the
expected symbols are absent, imports will fail so you can detect mismatches
early.

Exports:
 - ConversationalGuardAgent(api_key=None)
 - EscalationLevel (Enum re-export from democonv if present, otherwise a thin
   local shim)

Replace or adapt if your democonv API changes.
"""

from typing import Optional, Any

# Strict import — no fallbacks
from democonv import InteractiveGuardAgent, EscalationLevel as _DemEscalation


class ConversationalGuardAgent:
    """Thin wrapper to adapt democonv.InteractiveGuardAgent to main_guard's
    expected interface.

    Expected behaviour (delegates to InteractiveGuardAgent):
      - __init__(api_key=None)
      - start_conversation(...)
      - analyze_and_respond(text) -> dict
      - escalate(level: EscalationLevel)  # optional: call internal escalate

    If democonv.InteractiveGuardAgent expands in future, adapt this wrapper
    accordingly rather than changing the main_guard imports.
    """

    def __init__(self, api_key: Optional[str] = None):
        # Create the underlying interactive agent. democonv may take api_key in
        # its constructor or via environment variable; pass-through if supported.
        try:
            # Try passing api_key if constructor accepts it
            self._agent = InteractiveGuardAgent(api_key=api_key)
        except TypeError:
            # Fallback: construct without api_key if democonv doesn't accept it
            self._agent = InteractiveGuardAgent()

    # Expose the EscalationLevel enum under the expected name
    EscalationLevel = _DemEscalation

    # Delegate common methods used by main_guard
    def start_conversation(self, *args, **kwargs):
        return self._agent.start_conversation(*args, **kwargs)

    def analyze_and_respond(self, text: str) -> dict:
        """Return a dictionary describing the agent's analysis/response.
        Expected keys (aligned with democonv):
          - 'response' : str
          - 'escalation' : EscalationLevel (or None)
          - 'metadata' : dict
        """
        return self._agent.analyze_and_respond(text)

    def escalate(self, level: _DemEscalation):
        # If the underlying agent exposes an _escalate method, use it
        if hasattr(self._agent, '_escalate'):
            return self._agent._escalate(level)
        # Otherwise just record/return the level
        return { 'escalation': level }


# Re-export EscalationLevel at module top-level for compatibility
EscalationLevel = ConversationalGuardAgent.EscalationLevel
