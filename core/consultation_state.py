
# core/consultation_state.py

from typing import List, Optional, Dict

from config import (
    MAX_TURNS,
    SPECIALIST_ACTIVATION_TURN,
    HYBRID_ACTIVATION_TURN
)

from schemas import (
    ConversationTurn,
    ClinicalSummary,
    Diagnosis,
    DiagnosisOutput,
    EvidenceGapOutput,
    SpecialistEnsembleOutput,
    JudgeOutput,
    ConsultationResult,
    QuestionSelectionOutput,
    EvaluatedQuestion
)


class ConsultationState:

    # ==============================================
    # 1. Initialize consultation state
    # ==============================================

    def __init__(self, case_id: str):

        if not case_id.strip():

            raise ValueError(
                "Case ID cannot be empty."
            )

        self.case_id = case_id

        self.current_turn = 0

        self.conversation_history: List[
            ConversationTurn
        ] = []

        self.asked_questions: List[str] = []

        self.clinical_summary: Optional[
            ClinicalSummary
        ] = None

        self.predictions: Optional[
            DiagnosisOutput
        ] = None

        self.prediction_history: List[Dict] = []

        self.evidence_gaps = EvidenceGapOutput()

        self.ensemble_output: Optional[
            SpecialistEnsembleOutput
        ] = None

        # ------------------------------------------
        # Hybrid question selection
        # ------------------------------------------

        self.question_selection: Optional[
            QuestionSelectionOutput
        ] = None

        self.question_selection_history: List[
            QuestionSelectionOutput
        ] = []

        # ------------------------------------------
        # Consultation termination
        # ------------------------------------------

        self.terminated = False

        self.termination_reason: Optional[str] = None

        self.final_diagnosis: Optional[
            Diagnosis
        ] = None

        self.judgment: Optional[
            JudgeOutput
        ] = None

    # ==============================================
    # 2. Check whether consultation is active
    # ==============================================

    def _ensure_active(self):

        if self.terminated:

            raise RuntimeError(
                "Consultation has already terminated."
            )

    # ==============================================
    # 3. Start next consultation turn
    # ==============================================

    def start_next_turn(self) -> int:

        self._ensure_active()

        if self.current_turn >= MAX_TURNS:

            raise RuntimeError(
                "Maximum consultation turns reached."
            )

        if (
            len(self.conversation_history)
            != self.current_turn
        ):

            raise RuntimeError(
                "Previous conversation turn "
                "has not been completed."
            )

        if (
            len(self.prediction_history)
            != self.current_turn
        ):

            raise RuntimeError(
                "Previous diagnostic predictions "
                "have not been stored."
            )

        self.current_turn += 1

        # Clear previous ensemble output.
        # It will be replaced after specialist
        # reasoning in the current turn.

        self.ensemble_output = None

        # Clear the current question selection.
        # Previous selections remain available
        # in question_selection_history.

        self.question_selection = None

        return self.current_turn

    # ==============================================
    # 4. Store hybrid question-selection output
    # ==============================================

    def update_question_selection(
        self,
        selection: QuestionSelectionOutput
    ):

        """
        Store the complete question-selection
        record before asking the selected question
        to the actual Patient Agent.
        """

        self._ensure_active()

        # ------------------------------------------
        # Validate activation turn
        # ------------------------------------------

        if (
            self.current_turn
            < HYBRID_ACTIVATION_TURN
        ):

            raise RuntimeError(
                "Hybrid question selection is not "
                "active for the current turn."
            )

        # ------------------------------------------
        # Validate selection turn number
        # ------------------------------------------

        if selection.turn_number != self.current_turn:

            raise ValueError(
                "Question-selection turn does not "
                "match the current consultation turn."
            )

        # ------------------------------------------
        # Prevent duplicate selection records
        # ------------------------------------------

        if self.question_selection is not None:

            raise RuntimeError(
                "Question selection has already "
                "been stored for this turn."
            )

        if any(
            record.turn_number == self.current_turn

            for record
            in self.question_selection_history
        ):

            raise RuntimeError(
                "Question-selection history already "
                "contains the current turn."
            )

        # ------------------------------------------
        # Selection must happen before the actual
        # patient response is recorded.
        # ------------------------------------------

        if (
            len(self.conversation_history)
            != self.current_turn - 1
        ):

            raise RuntimeError(
                "Question selection must be stored "
                "before recording the current "
                "patient response."
            )

        # ------------------------------------------
        # Previous diagnostic state must exist.
        # ------------------------------------------

        if (
            self.predictions is None
            or self.clinical_summary is None
        ):

            raise RuntimeError(
                "Previous clinical summary and "
                "diagnostic predictions are required."
            )

        if (
            len(self.prediction_history)
            != self.current_turn - 1
        ):

            raise RuntimeError(
                "Question selection must use "
                "predictions from the previous turn."
            )

        # ------------------------------------------
        # Confirm the selection used the actual
        # prior diagnostic predictions.
        # ------------------------------------------

        actual_prior = self.predictions.model_copy(
            deep=True
        )

        selection_prior = (
            selection.prior_predictions.model_copy(
                deep=True
            )
        )

        actual_prior.predictions.sort(
            key=lambda diagnosis: diagnosis.conf,
            reverse=True
        )

        selection_prior.predictions.sort(
            key=lambda diagnosis: diagnosis.conf,
            reverse=True
        )

        if (
            actual_prior.model_dump()
            != selection_prior.model_dump()
        ):

            raise ValueError(
                "Question selection was generated "
                "using different prior predictions."
            )

        # ------------------------------------------
        # Revalidate the selection record.
        # ------------------------------------------

        validated_selection = (
            QuestionSelectionOutput.model_validate(
                selection.model_dump()
            )
        )

        # ------------------------------------------
        # Store independent snapshots.
        # ------------------------------------------

        self.question_selection = (
            validated_selection.model_copy(
                deep=True
            )
        )

        self.question_selection_history.append(
            validated_selection.model_copy(
                deep=True
            )
        )

        # Hypothetical predictions are stored
        # only inside question-selection records.
        #
        # They must never overwrite:
        #
        # self.predictions
        # self.clinical_summary
        # self.conversation_history
        # self.prediction_history

    # ==============================================
    # 5. Retrieve current selected question
    # ==============================================

    def get_selected_question(
        self
    ) -> Optional[EvaluatedQuestion]:

        if self.question_selection is None:

            return None

        return (
            self.question_selection
            .get_selected_question()
            .model_copy(deep=True)
        )

    # ==============================================
    # 6. Retrieve question-selection history
    # ==============================================

    def get_question_selection_history(
        self
    ) -> List[QuestionSelectionOutput]:

        """
        Return independent copies of all stored
        question-selection records.
        """

        return [

            selection.model_copy(deep=True)

            for selection
            in self.question_selection_history
        ]

    # ==============================================
    # 7. Serialize question-selection history
    # ==============================================

    def get_question_selection_history_json(
        self
    ) -> List[Dict]:

        """
        Return question-selection records in
        JSON-compatible dictionary format.

        This will be used by main.py when
        saving experiment results.
        """

        return [

            selection.model_dump(mode="json")

            for selection
            in self.question_selection_history
        ]

    # ==============================================
    # 8. Add question and patient answer
    # ==============================================

    def add_conversation_turn(
        self,
        question: str,
        answer: str
    ):

        self._ensure_active()

        if self.current_turn == 0:

            raise RuntimeError(
                "Consultation has not started."
            )

        if not question.strip():

            raise ValueError(
                "Question cannot be empty."
            )

        if not answer.strip():

            raise ValueError(
                "Patient answer cannot be empty."
            )

        if (
            len(self.conversation_history)
            >= self.current_turn
        ):

            raise RuntimeError(
                "Conversation already stored "
                "for this turn."
            )

        # ------------------------------------------
        # Validate the selected question in
        # hybrid questioning mode.
        # ------------------------------------------

        if self.question_selection is not None:

            selected_question = (
                self.question_selection
                .get_selected_question()
                .candidate.question
            )

            if (
                question.strip()
                != selected_question.strip()
            ):

                raise ValueError(
                    "The question asked to the patient "
                    "does not match the question "
                    "selected by the scoring engine."
                )

        # ------------------------------------------
        # Store actual question and patient answer.
        # ------------------------------------------

        conversation_turn = ConversationTurn(
            turn_number=self.current_turn,
            question=question,
            answer=answer
        )

        self.conversation_history.append(
            conversation_turn
        )

        self.asked_questions.append(question)

    # ==============================================
    # 9. Update clinical summary
    # ==============================================

    def update_summary(
        self,
        clinical_summary: ClinicalSummary
    ):

        self._ensure_active()

        if (
            self.current_turn == 0
            or len(self.conversation_history)
            != self.current_turn
        ):

            raise RuntimeError(
                "Current conversation turn "
                "must be recorded first."
            )

        if not clinical_summary.summary.strip():

            raise ValueError(
                "Clinical summary cannot be empty."
            )

        self.clinical_summary = (
            clinical_summary.model_copy(deep=True)
        )

    # ==============================================
    # 10. Update diagnostic predictions
    # ==============================================

    def update_predictions(
        self,
        predictions: DiagnosisOutput
    ):

        self._ensure_active()

        if (
            self.current_turn == 0
            or len(self.conversation_history)
            != self.current_turn
            or self.clinical_summary is None
        ):

            raise RuntimeError(
                "Clinical information must be "
                "available before storing predictions."
            )

        if (
            len(self.prediction_history)
            >= self.current_turn
        ):

            raise RuntimeError(
                "Predictions already stored "
                "for this turn."
            )

        # Store an independent copy
        # of actual diagnostic predictions.

        self.predictions = predictions.model_copy(
            deep=True
        )

        # Ensure descending confidence order.

        self.predictions.predictions.sort(
            key=lambda diagnosis: diagnosis.conf,
            reverse=True
        )

        # Preserve a snapshot for later analysis.

        self.prediction_history.append({

            "turn": self.current_turn,

            "predictions":
                self.predictions.model_dump()

        })

    # ==============================================
    # 11. Update evidence gaps
    # ==============================================

    def update_evidence_gaps(
        self,
        evidence_gaps: EvidenceGapOutput
    ):

        self._ensure_active()

        if (
            self.current_turn
            < SPECIALIST_ACTIVATION_TURN
            and evidence_gaps.diagnosis_specific_gaps
        ):

            raise ValueError(
                "Diagnosis-specific gaps are not "
                "allowed before specialist activation."
            )

        self.evidence_gaps = (
            evidence_gaps.model_copy(deep=True)
        )

    # ==============================================
    # 12. Update specialist ensemble output
    # ==============================================

    def update_ensemble_output(
        self,
        ensemble_output: SpecialistEnsembleOutput
    ):

        self._ensure_active()

        if (
            self.current_turn
            < SPECIALIST_ACTIVATION_TURN
        ):

            raise RuntimeError(
                "Specialist Ensemble is not active."
            )

        self.ensemble_output = (
            ensemble_output.model_copy(deep=True)
        )

    # ==============================================
    # 13. Get highest-confidence diagnosis
    # ==============================================

    def get_top_diagnosis(
        self
    ) -> Optional[Diagnosis]:

        if self.predictions is None:

            return None

        return max(
            self.predictions.predictions,
            key=lambda diagnosis: diagnosis.conf
        )

    # ==============================================
    # 14. Get highest confidence
    # ==============================================

    def get_highest_confidence(self) -> float:

        top_diagnosis = self.get_top_diagnosis()

        if top_diagnosis is None:

            return 0.0

        return top_diagnosis.conf

    # ==============================================
    # 15. Check specialist activation
    # ==============================================

    def is_specialist_phase(self) -> bool:

        return (
            self.current_turn
            >= SPECIALIST_ACTIVATION_TURN
        )

    # ==============================================
    # 16. Get remaining consultation turns
    # ==============================================

    def get_remaining_turns(self) -> int:

        return max(
            0,
            MAX_TURNS - self.current_turn
        )

    # ==============================================
    # 17. Terminate consultation
    # ==============================================

    def terminate(self, reason: str):

        self._ensure_active()

        if not reason.strip():

            raise ValueError(
                "Termination reason cannot be empty."
            )

        if (
            self.current_turn == 0
            or len(self.prediction_history)
            != self.current_turn
        ):

            raise RuntimeError(
                "Current turn must have completed "
                "diagnostic predictions."
            )

        top_diagnosis = self.get_top_diagnosis()

        if top_diagnosis is None:

            raise RuntimeError(
                "Cannot terminate without "
                "diagnostic predictions."
            )

        self.final_diagnosis = (
            top_diagnosis.model_copy(deep=True)
        )

        self.termination_reason = reason

        self.terminated = True

    # ==============================================
    # 18. Store Judge Agent output
    # ==============================================

    def set_judgment(
        self,
        judgment: JudgeOutput
    ):

        if not self.terminated:

            raise RuntimeError(
                "Judgment is only allowed "
                "after consultation termination."
            )

        if self.judgment is not None:

            raise RuntimeError(
                "Judgment has already been stored."
            )

        self.judgment = judgment.model_copy(
            deep=True
        )

    # ==============================================
    # 19. Generate final consultation result
    # ==============================================

    def to_result(self) -> ConsultationResult:

        if not self.terminated:

            raise RuntimeError(
                "Consultation has not terminated."
            )

        if (
            self.clinical_summary is None
            or self.predictions is None
            or self.final_diagnosis is None
            or self.termination_reason is None
            or self.judgment is None
        ):

            raise RuntimeError(
                "Final consultation result "
                "is incomplete."
            )

        result = ConsultationResult(
            case_id=self.case_id,

            total_turns=self.current_turn,

            conversation_history=(
                self.conversation_history
            ),

            clinical_summary=(
                self.clinical_summary
            ),

            final_predictions=self.predictions,

            final_diagnosis=self.final_diagnosis,

            termination_reason=(
                self.termination_reason
            ),

            judgment=self.judgment
        )

        return result.model_copy(deep=True)

    # ==============================================
    # 20. Display consultation state
    # ==============================================

    def __repr__(self) -> str:

        return (
            f"ConsultationState("
            f"case_id={self.case_id}, "
            f"current_turn={self.current_turn}, "
            f"terminated={self.terminated}, "
            f"highest_confidence="
            f"{self.get_highest_confidence()}, "
            f"question_selections="
            f"{len(self.question_selection_history)})"
        )
