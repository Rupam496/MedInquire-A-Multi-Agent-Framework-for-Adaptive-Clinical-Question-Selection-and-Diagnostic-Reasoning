
# core/orchestrator.py

from typing import Optional

from config import (
    MAX_TURNS,
    CONFIDENCE_THRESHOLD,
    EARLY_STOPPING,
    SPECIALIST_ACTIVATION_TURN,
    QUESTIONING_STRATEGY,
    QUESTIONING_STRATEGIES,
    HYBRID_ACTIVATION_TURN,
    INFORMATION_GAIN_WEIGHT,
    CONCENTRATION_WEIGHT
)

from core.llm_client import LLMClient
from core.consultation_state import ConsultationState
from core.stopping_criteria import StoppingCriteria
from core.question_selector import QuestionSelector

from agents.patient_agent import PatientAgent
from agents.question_agent import QuestionAgent
from agents.summarizer_agent import SummarizerAgent
from agents.diagnosis_agent import DiagnosisAgent
from agents.evidence_gap_agent import EvidenceGapAgent
from agents.specialist_ensemble import SpecialistEnsemble
from agents.selector_se_agent import SelectorSEAgent
from agents.judge_agent import JudgeAgent

from schemas import (
    PatientCase,
    Question,
    DiagnosisOutput,
    ConsultationResult,
    QuestionSelectionOutput
)


class Orchestrator:

    # ==============================================
    # 1. Initialize orchestrator
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient,
        max_turns: int = MAX_TURNS,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        early_stopping: bool = EARLY_STOPPING,
        verbose: bool = True,
        questioning_strategy: str = QUESTIONING_STRATEGY
    ):

        self.llm_client = llm_client

        self.verbose = verbose

        # ------------------------------------------
        # Validate questioning strategy
        # ------------------------------------------

        if questioning_strategy not in QUESTIONING_STRATEGIES:

            raise ValueError(
                "Unsupported questioning strategy: "
                f"{questioning_strategy}. "
                f"Available strategies: "
                f"{QUESTIONING_STRATEGIES}"
            )

        self.questioning_strategy = (
            questioning_strategy
        )

        # ------------------------------------------
        # Initialize stopping criteria
        # ------------------------------------------

        self.stopping_criteria = StoppingCriteria(
            max_turns=max_turns,
            confidence_threshold=confidence_threshold,
            early_stopping=early_stopping
        )

        # ------------------------------------------
        # Initialize reusable agents
        # ------------------------------------------

        self.question_agent = QuestionAgent(
            llm_client=llm_client
        )

        self.summarizer_agent = SummarizerAgent(
            llm_client=llm_client
        )

        self.diagnosis_agent = DiagnosisAgent(
            llm_client=llm_client
        )

        self.evidence_gap_agent = EvidenceGapAgent(
            llm_client=llm_client
        )

        self.specialist_ensemble = SpecialistEnsemble(
            llm_client=llm_client
        )

        self.selector_se_agent = SelectorSEAgent(
            llm_client=llm_client
        )

        self.judge_agent = JudgeAgent(
            llm_client=llm_client
        )

        # ------------------------------------------
        # Initialize hybrid Question Selector
        # ------------------------------------------

        self.question_selector: Optional[
            QuestionSelector
        ] = None

        # The Question Selector is initialized
        # only for hybrid questioning strategies.

        if self.questioning_strategy != "baseline":

            self.question_selector = QuestionSelector(
                llm_client=llm_client,

                strategy=self.questioning_strategy,

                ig_weight=INFORMATION_GAIN_WEIGHT,

                concentration_weight=(
                    CONCENTRATION_WEIGHT
                ),

                # Reuse the existing Question Agent.
                question_agent=self.question_agent
            )

        # The Patient Agent will be initialized
        # separately for every patient case.

        self.last_state: Optional[
            ConsultationState
        ] = None

    # ==============================================
    # 2. Logging helper
    # ==============================================

    def _log(self, message: str):

        if self.verbose:

            print(message, flush=True)

    # ==============================================
    # 3. Run complete patient consultation
    # ==============================================

    def run(
        self,
        patient_case: PatientCase
    ) -> ConsultationResult:

        # Initialize a fresh consultation state

        state = ConsultationState(
            case_id=patient_case.case_id
        )

        self.last_state = state

        # Initialize Patient Agent using only
        # the permitted clinical case information.

        patient_agent = PatientAgent(
            llm_client=self.llm_client,
            case_description=(
                patient_case.case_description
            )
        )

        self._log("\n" + "=" * 60)
        self._log("STARTING CONSULTATION")
        self._log("=" * 60)

        self._log(
            f"Patient ID: {patient_case.case_id}"
        )

        self._log(
            f"Maximum turns: "
            f"{self.stopping_criteria.max_turns}"
        )

        self._log(
            f"Confidence threshold: "
            f"{self.stopping_criteria.confidence_threshold}%"
        )

        self._log(
            f"Early stopping: "
            f"{self.stopping_criteria.early_stopping}"
        )

        self._log(
            f"Questioning strategy: "
            f"{self.questioning_strategy}"
        )

        if self.questioning_strategy != "baseline":

            self._log(
                f"Hybrid activation turn: "
                f"{HYBRID_ACTIVATION_TURN}"
            )

            if self.questioning_strategy == "ig_gini":

                self._log(
                    f"Information Gain weight: "
                    f"{INFORMATION_GAIN_WEIGHT:.6f}"
                )

                self._log(
                    f"Concentration weight: "
                    f"{CONCENTRATION_WEIGHT:.6f}"
                )

        # ==========================================
        # 4. Main consultation loop
        # ==========================================

        while not state.terminated:

            # Start the next consultation turn

            turn = state.start_next_turn()

            self._log("\n" + "=" * 60)

            self._log(
                f"TURN {turn}/"
                f"{self.stopping_criteria.max_turns}"
            )

            self._log("=" * 60)

            # --------------------------------------
            # 4.1 Generate the next question
            # --------------------------------------

            # This method automatically selects
            # baseline or hybrid questioning.

            question = self._generate_question(
                state=state
            )

            self._log(
                f"\nDoctor: {question.question}"
            )

            # --------------------------------------
            # 4.2 Patient Agent
            # --------------------------------------

            # Only the selected question is sent
            # to the actual Patient Agent.

            patient_response = (
                patient_agent.answer_question(
                    question.question
                )
            )

            self._log(
                f"Patient: {patient_response.answer}"
            )

            # --------------------------------------
            # 4.3 Update conversation state
            # --------------------------------------

            # Store only the actual patient response.
            #
            # Hypothetical Yes/No answers are never
            # added to the real conversation history.

            state.add_conversation_turn(
                question=question.question,
                answer=patient_response.answer
            )

            # --------------------------------------
            # 4.4 Summarizer Agent
            # --------------------------------------

            clinical_summary = (
                self.summarizer_agent.summarize(
                    state.conversation_history
                )
            )

            state.update_summary(
                clinical_summary
            )

            self._log("\nClinical Summary:")

            self._log(
                clinical_summary.summary
            )

            # --------------------------------------
            # 4.5 Generate diagnostic predictions
            # --------------------------------------

            # Generate fresh diagnostic predictions
            # from the actual updated clinical summary.
            #
            # Do not reuse hypothetical predictions
            # as actual diagnostic predictions.

            predictions = (
                self._generate_predictions(
                    state=state
                )
            )

            state.update_predictions(
                predictions
            )

            self._display_predictions(
                state
            )

            # --------------------------------------
            # 4.6 Evaluate stopping criteria
            # --------------------------------------

            # Stopping criteria use only actual
            # diagnostic confidence scores.

            stop, reason = (
                self.stopping_criteria.should_stop(
                    state
                )
            )

            if stop:

                if reason is None:

                    raise RuntimeError(
                        "Stopping reason is missing."
                    )

                state.terminate(
                    reason=reason
                )

                self._log(
                    "\nStopping condition satisfied."
                )

                self._log(
                    f"Reason: {reason}"
                )

                # No evidence gap generation
                # on the terminating turn.

                break

            # --------------------------------------
            # 4.7 Evidence Gap Agent
            # --------------------------------------

            gap_predictions = None

            if state.is_specialist_phase():

                gap_predictions = (
                    state.predictions
                )

            evidence_gaps = (
                self.evidence_gap_agent.identify_gaps(
                    turn_number=turn,
                    clinical_summary=state.clinical_summary,
                    predictions=gap_predictions
                )
            )

            state.update_evidence_gaps(
                evidence_gaps
            )

            self._display_evidence_gaps(
                state
            )

            self._log(
                "\nStopping condition not satisfied."
            )

            remaining_turns = (
                self.stopping_criteria.max_turns
                - state.current_turn
            )

            self._log(
                f"Remaining turns: {remaining_turns}"
            )

        # ==========================================
        # 5. Evaluate final diagnosis
        # ==========================================

        if state.final_diagnosis is None:

            raise RuntimeError(
                "Final diagnosis was not selected."
            )

        self._log("\n" + "=" * 60)

        self._log("CONSULTATION TERMINATED")

        self._log("=" * 60)

        self._log(
            f"Total turns: {state.current_turn}"
        )

        self._log(
            f"Questioning strategy: "
            f"{self.questioning_strategy}"
        )

        self._log(
            f"Termination reason: "
            f"{state.termination_reason}"
        )

        self._log(
            f"Final diagnosis: "
            f"{state.final_diagnosis.disease}"
        )

        self._log(
            f"Final confidence: "
            f"{state.final_diagnosis.conf}%"
        )

        # Display hybrid question-selection summary.

        self._display_question_selection_summary(
            state
        )

        # Ground truth is supplied ONLY now,
        # after the consultation has terminated.

        judgment = self.judge_agent.judge(
            predicted_diagnosis=(
                state.final_diagnosis.disease
            ),
            ground_truth=(
                patient_case.ground_truth
            )
        )

        state.set_judgment(
            judgment
        )

        self._log(
            f"\nGround truth: "
            f"{patient_case.ground_truth}"
        )

        self._log(
            f"Correct diagnosis: {judgment.same}"
        )

        self._log(
            f"Judge explanation: "
            f"{judgment.explanation}"
        )

        # ==========================================
        # 6. Return final consultation result
        # ==========================================

        return state.to_result()

    # ==============================================
    # 7. Generate question according to strategy
    # ==============================================

    def _generate_question(
        self,
        state: ConsultationState
    ) -> Question:

        """
        Generate the next clinical question using
        the configured questioning strategy.

        Baseline:
            Original Question Agent.

        Hybrid:
            Three candidate questions,
            six hypothetical simulations,
            mathematical scoring,
            maximum-score selection.
        """

        turn = state.current_turn

        # ------------------------------------------
        # Determine whether hybrid questioning
        # is active for this consultation turn.
        # ------------------------------------------

        hybrid_active = (
            self.questioning_strategy != "baseline"
            and turn >= HYBRID_ACTIVATION_TURN
        )

        # ==========================================
        # Mode 1: Original baseline questioning
        # ==========================================

        if not hybrid_active:

            self._log(
                "\nQuestioning mode: Original"
            )

            # Preserve original questioning logic.
            #
            # Turn 10 question is still general.
            # Turn 11 receives Selector-SE predictions
            # produced at the end of turn 10.

            question_predictions = None

            if turn > SPECIALIST_ACTIVATION_TURN:

                question_predictions = (
                    state.predictions
                )

            return self.question_agent.generate_question(
                turn_number=turn,
                clinical_summary=state.clinical_summary,
                asked_questions=state.asked_questions,
                evidence_gaps=state.evidence_gaps,
                predictions=question_predictions
            )

        # ==========================================
        # Mode 2: Hybrid questioning
        # ==========================================

        self._log(
            f"\nQuestioning mode: "
            f"Hybrid ({self.questioning_strategy})"
        )

        if self.question_selector is None:

            raise RuntimeError(
                "Hybrid Question Selector "
                "has not been initialized."
            )

        if state.clinical_summary is None:

            raise RuntimeError(
                "Previous clinical summary is required "
                "for hybrid questioning."
            )

        if state.predictions is None:

            raise RuntimeError(
                "Previous diagnostic predictions "
                "are required for hybrid questioning."
            )

        self._log(
            "Generating three candidate questions..."
        )

        self._log(
            "Performing six hypothetical diagnostic "
            "simulations..."
        )

        # ------------------------------------------
        # Generate, evaluate and select questions
        # ------------------------------------------

        selection = (
            self.question_selector.select_question(
                turn_number=turn,
                clinical_summary=state.clinical_summary,
                prior_predictions=state.predictions,
                asked_questions=state.asked_questions,
                evidence_gaps=state.evidence_gaps
            )
        )

        # Ensure the selection strategy matches
        # the current experiment configuration.

        if selection.strategy != self.questioning_strategy:

            raise RuntimeError(
                "Question-selection strategy does not "
                "match the Orchestrator configuration."
            )

        # ------------------------------------------
        # Store complete question-selection record
        # ------------------------------------------

        state.update_question_selection(
            selection
        )

        # ------------------------------------------
        # Display candidate questions and scores
        # ------------------------------------------

        self._display_question_selection(
            selection
        )

        # ------------------------------------------
        # Retrieve the winning question
        # ------------------------------------------

        selected = state.get_selected_question()

        if selected is None:

            raise RuntimeError(
                "Hybrid question selection "
                "did not produce a selected question."
            )

        return Question(
            question=selected.candidate.question
        )

    # ==============================================
    # 8. Generate predictions according to phase
    # ==============================================

    def _generate_predictions(
        self,
        state: ConsultationState
    ) -> DiagnosisOutput:

        if state.clinical_summary is None:

            raise RuntimeError(
                "Clinical summary is unavailable."
            )

        # ------------------------------------------
        # Phase 1: General diagnostic reasoning
        # ------------------------------------------

        if not state.is_specialist_phase():

            self._log(
                "\nDiagnostic mode: General Physician"
            )

            return self.diagnosis_agent.diagnose(
                state.clinical_summary
            )

        # ------------------------------------------
        # Phase 2: Specialist Ensemble
        # ------------------------------------------

        self._log(
            "\nDiagnostic mode: Specialist Ensemble"
        )

        self._log(
            "Executing specialist physicians..."
        )

        ensemble_output = (
            self.specialist_ensemble.diagnose(
                turn_number=state.current_turn,
                clinical_summary=state.clinical_summary
            )
        )

        state.update_ensemble_output(
            ensemble_output
        )

        total_candidates = sum(
            len(report.predictions)
            for report in (
                ensemble_output.specialist_predictions
            )
        )

        self._log(
            f"Physicians completed: "
            f"{len(ensemble_output.specialist_predictions)}"
        )

        self._log(
            f"Candidate entries: {total_candidates}"
        )

        # ------------------------------------------
        # Selector-SE Agent
        # ------------------------------------------

        self._log(
            "Executing Selector-SE Agent..."
        )

        predictions = (
            self.selector_se_agent.select(
                clinical_summary=state.clinical_summary,
                ensemble_output=ensemble_output
            )
        )

        return predictions

    # ==============================================
    # 9. Display hybrid question-selection results
    # ==============================================

    def _display_question_selection(
        self,
        selection: QuestionSelectionOutput
    ):

        if not self.verbose:

            return

        self._log("\nCandidate Question Evaluation:")

        self._log(
            f"Strategy: {selection.strategy}"
        )

        for item in selection.evaluated_questions:

            candidate = item.candidate

            scores = item.scores

            selected_marker = ""

            if (
                candidate.question_id
                == selection.selected_question_id
            ):

                selected_marker = " [SELECTED]"

            self._log(
                f"\n{candidate.question_id}"
                f"{selected_marker}"
            )

            self._log(
                f"   Source: {candidate.source}"
            )

            self._log(
                f"   Question: {candidate.question}"
            )

            if candidate.source == "discriminatory":

                self._log(
                    f"   Disease comparison: "
                    f"{candidate.leading_disease} "
                    f"vs {candidate.alternative_disease}"
                )

            # --------------------------------------
            # Entropy and Information Gain
            # --------------------------------------

            self._log(
                f"   Prior entropy: "
                f"{scores.prior_entropy:.6f}"
            )

            self._log(
                f"   Yes entropy: "
                f"{scores.yes_entropy:.6f}"
            )

            self._log(
                f"   No entropy: "
                f"{scores.no_entropy:.6f}"
            )

            self._log(
                f"   Expected entropy: "
                f"{scores.expected_entropy:.6f}"
            )

            self._log(
                f"   Information Gain: "
                f"{scores.information_gain:.6f}"
            )

            # --------------------------------------
            # Gini and Concentration
            # --------------------------------------

            self._log(
                f"   Gini Yes: "
                f"{scores.gini_yes:.6f}"
            )

            self._log(
                f"   Gini No: "
                f"{scores.gini_no:.6f}"
            )

            self._log(
                f"   Concentration: "
                f"{scores.concentration:.6f}"
            )

            # --------------------------------------
            # Final score
            # --------------------------------------

            self._log(
                f"   Final score: "
                f"{scores.final_score:.6f}"
            )

        # ------------------------------------------
        # Display selected question
        # ------------------------------------------

        selected = selection.get_selected_question()

        self._log("\nQuestion Selection Result:")

        self._log(
            f"Selected candidate: "
            f"{selected.candidate.question_id}"
        )

        self._log(
            f"Selected source: "
            f"{selected.candidate.source}"
        )

        self._log(
            f"Selected question: "
            f"{selected.candidate.question}"
        )

        self._log(
            f"Selected score: "
            f"{selected.scores.final_score:.6f}"
        )

    # ==============================================
    # 10. Display question-selection summary
    # ==============================================

    def _display_question_selection_summary(
        self,
        state: ConsultationState
    ):

        if not self.verbose:

            return

        if not state.question_selection_history:

            return

        selection_counts = {
            "Q1": 0,
            "Q2": 0,
            "Q3": 0
        }

        total_candidates = 0

        for selection in state.question_selection_history:

            selection_counts[
                selection.selected_question_id
            ] += 1

            total_candidates += len(
                selection.evaluated_questions
            )

        self._log(
            "\nHybrid Question Selection Summary:"
        )

        self._log(
            f"Hybrid selection turns: "
            f"{len(state.question_selection_history)}"
        )

        self._log(
            f"Candidate questions evaluated: "
            f"{total_candidates}"
        )

        self._log(
            f"Hypothetical simulations completed: "
            f"{total_candidates * 2}"
        )

        self._log(
            f"Q1 selected: "
            f"{selection_counts['Q1']} times"
        )

        self._log(
            f"Q2 selected: "
            f"{selection_counts['Q2']} times"
        )

        self._log(
            f"Q3 selected: "
            f"{selection_counts['Q3']} times"
        )

    # ==============================================
    # 11. Display diagnostic predictions
    # ==============================================

    def _display_predictions(
        self,
        state: ConsultationState
    ):

        if state.predictions is None:

            return

        self._log("\nCandidate Diagnoses:")

        for index, diagnosis in enumerate(
            state.predictions.predictions,
            start=1
        ):

            self._log(
                f"\n{index}. {diagnosis.disease}"
            )

            self._log(
                f"   Confidence: {diagnosis.conf}%"
            )

            self._log(
                f"   Reason: {diagnosis.reason}"
            )

        total_confidence = sum(
            d.conf
            for d in state.predictions.predictions
        )

        self._log(
            f"\nTotal confidence: "
            f"{total_confidence}"
        )

        self._log(
            f"Highest confidence: "
            f"{state.get_highest_confidence()}%"
        )

    # ==============================================
    # 12. Display evidence gaps
    # ==============================================

    def _display_evidence_gaps(
        self,
        state: ConsultationState
    ):

        self._log("\nGeneral Evidence Gaps:")

        if not state.evidence_gaps.general_gaps:

            self._log("None")

        for index, gap in enumerate(
            state.evidence_gaps.general_gaps,
            start=1
        ):

            self._log(
                f"{index}. {gap}"
            )

        self._log(
            "\nDiagnosis-Specific Evidence Gaps:"
        )

        if not (
            state.evidence_gaps.diagnosis_specific_gaps
        ):

            self._log("None")

        for index, gap in enumerate(
            state.evidence_gaps.diagnosis_specific_gaps,
            start=1
        ):

            self._log(
                f"{index}. Disease: {gap.disease}"
            )

            self._log(
                f"   Missing evidence: "
                f"{gap.missing_evidence}"
            )
