
# core/question_selector.py

import math

from typing import List, Optional

from config import (
    MAX_TURNS,
    HYBRID_ACTIVATION_TURN,
    SPECIALIST_ACTIVATION_TURN,
    INFORMATION_GAIN_WEIGHT,
    CONCENTRATION_WEIGHT
)

from core.llm_client import LLMClient

from core.deig import (
    calculate_deig,
    validate_scoring_weights
)

from agents.question_agent import QuestionAgent

from agents.discriminatory_question_agent import (
    DiscriminatoryQuestionAgent
)

from agents.hypothetical_diagnosis_agent import (
    HypotheticalDiagnosisAgent
)

from schemas import (
    ClinicalSummary,
    DiagnosisOutput,
    EvidenceGapOutput,
    CandidateQuestion,
    CandidateQuestionOutput,
    EvaluatedQuestion,
    QuestionSelectionOutput
)


class QuestionSelector:

    # ==============================================
    # 1. Initialize the Question Selector
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient,
        strategy: str = "ig_gini",
        ig_weight: float = INFORMATION_GAIN_WEIGHT,
        concentration_weight: float = CONCENTRATION_WEIGHT,
        question_agent: Optional[QuestionAgent] = None
    ):

        if strategy not in (
            "ig_only",
            "ig_gini"
        ):

            raise ValueError(
                f"Unsupported question selection "
                f"strategy: {strategy}"
            )

        validate_scoring_weights(
            ig_weight,
            concentration_weight
        )

        self.strategy = strategy

        self.ig_weight = ig_weight

        self.concentration_weight = (
            concentration_weight
        )

        # Reuse the existing Question Agent
        # when supplied by the Orchestrator.

        self.question_agent = (
            question_agent
            if question_agent is not None
            else QuestionAgent(llm_client)
        )

        self.discriminatory_agent = (
            DiscriminatoryQuestionAgent(
                llm_client
            )
        )

        self.hypothetical_agent = (
            HypotheticalDiagnosisAgent(
                llm_client
            )
        )

    # ==============================================
    # 2. Generate all three candidate questions
    # ==============================================

    def generate_candidates(
        self,
        turn_number: int,
        clinical_summary: ClinicalSummary,
        prior_predictions: DiagnosisOutput,
        asked_questions: Optional[List[str]] = None,
        evidence_gaps: Optional[EvidenceGapOutput] = None
    ) -> CandidateQuestionOutput:

        """
        Generate three candidate questions.

        Q1: D1 versus D2
        Q2: D1 versus D3
        Q3: Existing MeDxAgent questioning approach
        """

        # ------------------------------------------
        # Validate consultation turn
        # ------------------------------------------

        if not (
            HYBRID_ACTIVATION_TURN
            <= turn_number
            <= MAX_TURNS
        ):

            raise ValueError(
                f"Invalid hybrid questioning turn: "
                f"{turn_number}"
            )

        if (
            clinical_summary is None
            or not clinical_summary.summary.strip()
        ):

            raise ValueError(
                "A non-empty clinical summary "
                "is required"
            )

        if prior_predictions is None:

            raise ValueError(
                "Prior diagnostic predictions "
                "are required"
            )

        prior_errors = (
            self.hypothetical_agent
            ._validate_predictions(
                prior_predictions
            )
        )

        if prior_errors:

            raise ValueError(
                "Invalid prior predictions:\n"
                + "\n".join(prior_errors)
            )

        asked_questions = list(
            asked_questions or []
        )

        if evidence_gaps is None:

            evidence_gaps = EvidenceGapOutput()

        # ------------------------------------------
        # Preserve original questioning phase
        # ------------------------------------------

        # The specialist ensemble first produces
        # predictions after the patient responds
        # in turn 10.
        #
        # Therefore, Q3 uses general questioning
        # through turn 10.
        #
        # Q3 uses differential questioning from
        # turn 11 onward.

        q3_predictions = None

        if (
            turn_number
            > SPECIALIST_ACTIVATION_TURN
        ):

            q3_predictions = prior_predictions

        # ------------------------------------------
        # Generate Q3 using existing Question Agent
        # ------------------------------------------

        existing_question = (
            self.question_agent
            .generate_binary_question(
                turn_number=turn_number,
                clinical_summary=clinical_summary,
                asked_questions=asked_questions.copy(),
                evidence_gaps=evidence_gaps,
                predictions=q3_predictions
            )
        )

        q3 = CandidateQuestion(
            question_id="Q3",
            question=existing_question.question,
            source="existing"
        )

        # ------------------------------------------
        # Generate Q1 and Q2
        # ------------------------------------------

        discriminatory_output = (
            self.discriminatory_agent
            .generate_questions(
                turn_number=turn_number,
                clinical_summary=clinical_summary,
                predictions=prior_predictions,
                asked_questions=asked_questions.copy(),
                evidence_gaps=evidence_gaps,

                # Prevent Q1 or Q2 from
                # duplicating Q3.

                excluded_questions=[
                    q3.question
                ]
            )
        )

        # ------------------------------------------
        # Combine all three candidates
        # ------------------------------------------

        candidates = (
            list(discriminatory_output.questions)
            + [q3]
        )

        candidates.sort(
            key=lambda item: item.question_id
        )

        candidate_output = CandidateQuestionOutput(
            questions=candidates
        )

        # ------------------------------------------
        # Final candidate validation
        # ------------------------------------------

        self._validate_candidates(
            candidate_output=candidate_output,
            asked_questions=asked_questions
        )

        return candidate_output

    # ==============================================
    # 3. Validate all candidate questions
    # ==============================================

    @staticmethod
    def _validate_candidates(
        candidate_output: CandidateQuestionOutput,
        asked_questions: List[str]
    ) -> None:

        previous_questions = {
            QuestionAgent._normalize_question(
                question
            )

            for question in asked_questions
        }

        generated_questions = set()

        for candidate in candidate_output.questions:

            question_text = candidate.question

            # Binary question validation

            if not QuestionAgent.is_binary_question(
                question_text
            ):

                raise ValueError(
                    f"{candidate.question_id} is "
                    "not a valid binary question"
                )

            normalized = (
                QuestionAgent._normalize_question(
                    question_text
                )
            )

            # Prevent repeated questions

            if normalized in previous_questions:

                raise ValueError(
                    f"{candidate.question_id} "
                    "duplicates an already "
                    "asked question"
                )

            # Prevent duplicate candidates

            if normalized in generated_questions:

                raise ValueError(
                    f"{candidate.question_id} "
                    "duplicates another candidate"
                )

            generated_questions.add(
                normalized
            )

    # ==============================================
    # 4. Evaluate one candidate question
    # ==============================================

    def evaluate_question(
        self,
        clinical_summary: ClinicalSummary,
        prior_predictions: DiagnosisOutput,
        candidate_question: CandidateQuestion
    ) -> EvaluatedQuestion:

        """
        Simulate hypothetical Yes and No answers,
        calculate IG and Con, and return the
        complete evaluation of one question.
        """

        # ------------------------------------------
        # Perform hypothetical simulations
        # ------------------------------------------

        hypothetical_predictions = (
            self.hypothetical_agent
            .simulate_question(
                clinical_summary=clinical_summary,
                prior_predictions=prior_predictions,
                candidate_question=candidate_question
            )
        )

        # ------------------------------------------
        # Calculate mathematical scores
        # ------------------------------------------

        scores = calculate_deig(
            prior_predictions=prior_predictions,
            hypothetical_predictions=(
                hypothetical_predictions
            ),
            strategy=self.strategy,
            ig_weight=self.ig_weight,
            concentration_weight=(
                self.concentration_weight
            )
        )

        if not math.isfinite(
            scores.final_score
        ):

            raise ValueError(
                "Final question score must be finite"
            )

        # ------------------------------------------
        # Return structured evaluation
        # ------------------------------------------

        return EvaluatedQuestion(
            candidate=candidate_question,
            hypothetical_predictions=(
                hypothetical_predictions
            ),
            scores=scores
        )

    # ==============================================
    # 5. Select the highest-scoring question
    # ==============================================

    def select_question(
        self,
        turn_number: int,
        clinical_summary: ClinicalSummary,
        prior_predictions: DiagnosisOutput,
        asked_questions: Optional[List[str]] = None,
        evidence_gaps: Optional[EvidenceGapOutput] = None
    ) -> QuestionSelectionOutput:

        """
        Complete hybrid question-selection pipeline.

        1. Generate three candidate questions.
        2. Simulate Yes and No for each question.
        3. Calculate mathematical scores.
        4. Select the highest-scoring question.
        5. Return the complete selection record.
        """

        if prior_predictions is None:

            raise ValueError(
                "Prior predictions are required"
            )

        # Preserve an independent snapshot of
        # the prior diagnostic state.

        prior_snapshot = (
            prior_predictions.model_copy(
                deep=True
            )
        )

        prior_snapshot.predictions.sort(
            key=lambda item: item.conf,
            reverse=True
        )

        # ------------------------------------------
        # Generate candidate questions
        # ------------------------------------------

        candidate_output = self.generate_candidates(
            turn_number=turn_number,
            clinical_summary=clinical_summary,
            prior_predictions=prior_snapshot,
            asked_questions=asked_questions,
            evidence_gaps=evidence_gaps
        )

        evaluated_questions = []

        # ------------------------------------------
        # Evaluate each candidate independently
        # ------------------------------------------

        for candidate in candidate_output.questions:

            evaluated_question = (
                self.evaluate_question(
                    clinical_summary=clinical_summary,
                    prior_predictions=prior_snapshot,
                    candidate_question=candidate
                )
            )

            evaluated_questions.append(
                evaluated_question
            )

        # ------------------------------------------
        # Select the highest-scoring question
        # ------------------------------------------

        best_score = max(
            item.scores.final_score
            for item in evaluated_questions
        )

        tied_questions = [

            item

            for item in evaluated_questions

            if math.isclose(
                item.scores.final_score,
                best_score,
                rel_tol=0.0,
                abs_tol=1e-9
            )
        ]

        # Tie-breaking policy:
        #
        # Prefer Q3 (existing approach)
        # when scores are numerically equal.
        #
        # Otherwise prefer Q1 before Q2.

        tie_priority = {
            "Q3": 0,
            "Q1": 1,
            "Q2": 2
        }

        selected = min(
            tied_questions,
            key=lambda item: tie_priority[
                item.candidate.question_id
            ]
        )

        # ------------------------------------------
        # Return complete question-selection record
        # ------------------------------------------

        return QuestionSelectionOutput(
            turn_number=turn_number,
            strategy=self.strategy,
            prior_predictions=prior_snapshot,
            evaluated_questions=evaluated_questions,
            selected_question_id=(
                selected.candidate.question_id
            )
        )
