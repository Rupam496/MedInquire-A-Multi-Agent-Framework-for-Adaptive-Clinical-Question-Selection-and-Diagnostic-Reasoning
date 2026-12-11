
# core/stopping_criteria.py

from typing import Tuple, Optional

from config import (
    MAX_TURNS,
    CONFIDENCE_THRESHOLD,
    EARLY_STOPPING
)

from core.consultation_state import ConsultationState


class StoppingCriteria:

    # ==============================================
    # 1. Initialize stopping criteria
    # ==============================================

    def __init__(
        self,
        max_turns: int = MAX_TURNS,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        early_stopping: bool = EARLY_STOPPING
    ):

        # Validate maximum turns
        if not 1 <= max_turns <= MAX_TURNS:

            raise ValueError(
                f"Maximum turns must be between "
                f"1 and {MAX_TURNS}."
            )

        # Validate confidence threshold
        if not 0 <= confidence_threshold <= 100:

            raise ValueError(
                "Confidence threshold must be "
                "between 0 and 100."
            )

        self.max_turns = max_turns

        self.confidence_threshold = (
            confidence_threshold
        )

        self.early_stopping = early_stopping

    # ==============================================
    # 2. Evaluate stopping conditions
    # ==============================================

    def should_stop(
        self,
        state: ConsultationState
    ) -> Tuple[bool, Optional[str]]:

        # ------------------------------------------
        # Check whether consultation already ended
        # ------------------------------------------

        if state.terminated:

            return True, state.termination_reason

        # ------------------------------------------
        # Consultation has not started
        # ------------------------------------------

        if state.current_turn == 0:

            return False, None

        # ------------------------------------------
        # Verify current turn is complete
        # ------------------------------------------

        if (
            len(state.conversation_history)
            != state.current_turn
            or len(state.prediction_history)
            != state.current_turn
            or state.predictions is None
        ):

            raise RuntimeError(
                "Stopping criteria can only be "
                "evaluated after the current turn "
                "has completed diagnostic predictions."
            )

        # ------------------------------------------
        # Get highest diagnostic confidence
        # ------------------------------------------

        highest_confidence = (
            state.get_highest_confidence()
        )

        # ------------------------------------------
        # Condition 1: Confidence-based stopping
        # ------------------------------------------

        if (
            self.early_stopping
            and highest_confidence
            >= self.confidence_threshold
        ):

            return (
                True,
                "confidence_threshold_reached"
            )

        # ------------------------------------------
        # Condition 2: Maximum turns reached
        # ------------------------------------------

        if state.current_turn >= self.max_turns:

            return (
                True,
                "max_turns_reached"
            )

        # ------------------------------------------
        # Continue consultation
        # ------------------------------------------

        return False, None

    # ==============================================
    # 3. Display stopping criteria configuration
    # ==============================================

    def __repr__(self) -> str:

        return (
            f"StoppingCriteria("
            f"max_turns={self.max_turns}, "
            f"confidence_threshold="
            f"{self.confidence_threshold}, "
            f"early_stopping={self.early_stopping})"
        )
