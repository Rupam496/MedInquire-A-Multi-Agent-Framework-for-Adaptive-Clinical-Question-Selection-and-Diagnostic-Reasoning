
# agents/discriminatory_question_agent.py

import json

from typing import List, Optional

from agents.base_agent import BaseAgent
from agents.question_agent import QuestionAgent

from core.llm_client import LLMClient

from schemas import (
    ClinicalSummary,
    DiagnosisOutput,
    EvidenceGapOutput,
    DiscriminatoryQuestionOutput
)

from config import (
    MAX_TURNS,
    HYBRID_ACTIVATION_TURN,
    TOP_K_DIAGNOSES
)


class DiscriminatoryQuestionAgent(BaseAgent):

    # ==============================================
    # 1. Initialize the agent
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="DiscriminatoryQuestionAgent",
            llm_client=llm_client,
            prompt_file="discriminatory_question_prompt.txt"
        )

    # ==============================================
    # 2. Generate discriminatory questions
    # ==============================================

    def generate_questions(
        self,
        turn_number: int,
        clinical_summary: ClinicalSummary,
        predictions: DiagnosisOutput,
        asked_questions: Optional[List[str]] = None,
        evidence_gaps: Optional[EvidenceGapOutput] = None,
        excluded_questions: Optional[List[str]] = None
    ) -> DiscriminatoryQuestionOutput:

        """
        Generate two discriminatory questions.

        Q1: D1 versus D2
        Q2: D1 versus D3

        D1 is the diagnosis with the highest
        confidence score.
        """

        # ------------------------------------------
        # Validate inputs
        # ------------------------------------------

        if not (
            HYBRID_ACTIVATION_TURN
            <= turn_number
            <= MAX_TURNS
        ):

            raise ValueError(
                "Invalid turn for discriminatory "
                f"questioning: {turn_number}"
            )

        if clinical_summary is None:

            raise ValueError(
                "Clinical summary is required"
            )

        if predictions is None:

            raise ValueError(
                "Diagnostic predictions are required"
            )

        if len(predictions.predictions) != TOP_K_DIAGNOSES:

            raise ValueError(
                f"Exactly {TOP_K_DIAGNOSES} "
                "diagnoses are required"
            )

        if asked_questions is None:

            asked_questions = []

        if excluded_questions is None:

            excluded_questions = []

        if evidence_gaps is None:

            evidence_gaps = EvidenceGapOutput()

        # ------------------------------------------
        # Rank diagnoses by confidence
        # ------------------------------------------

        ranked_predictions = sorted(
            predictions.predictions,
            key=lambda item: item.conf,
            reverse=True
        )

        d1 = ranked_predictions[0]

        d2 = ranked_predictions[1]

        d3 = ranked_predictions[2]

        normalized_diseases = {
            self._normalize_disease(item.disease)
            for item in ranked_predictions
        }

        if (
            len(normalized_diseases) != 3
            or "" in normalized_diseases
        ):

            raise ValueError(
                "Three distinct, non-empty "
                "diagnoses are required"
            )

        # ------------------------------------------
        # Prepare diagnostic information
        # ------------------------------------------

        ranked_diagnoses = [
            {
                "rank": f"D{index + 1}",
                "disease": diagnosis.disease,
                "confidence": diagnosis.conf,
                "reason": diagnosis.reason
            }

            for index, diagnosis in enumerate(
                ranked_predictions
            )
        ]

        diagnosis_json = json.dumps(
            ranked_diagnoses,
            indent=2,
            ensure_ascii=False
        )

        previous_questions_json = json.dumps(
            asked_questions,
            indent=2,
            ensure_ascii=False
        )

        excluded_questions_json = json.dumps(
            excluded_questions,
            indent=2,
            ensure_ascii=False
        )

        evidence_gap_json = (
            evidence_gaps.model_dump_json(
                indent=2
            )
        )

        # ------------------------------------------
        # Construct the user prompt
        # ------------------------------------------

        user_prompt = (
            f"Current Turn: {turn_number}\n"
            f"Maximum Turns: {MAX_TURNS}\n"
            f"Remaining Turns Including Current Turn: "
            f"{MAX_TURNS - turn_number + 1}\n\n"

            "Clinical Summary:\n"
            f"{clinical_summary.summary}\n\n"

            "Ranked Candidate Diagnoses:\n"
            f"{diagnosis_json}\n\n"

            "Previously Asked Questions:\n"
            f"{previous_questions_json}\n\n"

            "Other Candidate Questions to Avoid:\n"
            f"{excluded_questions_json}\n\n"

            "Evidence Gap Report:\n"
            f"{evidence_gap_json}\n\n"

            "Required Disease Comparisons:\n"

            f"Q1: Challenge {d1.disease} "
            f"and support {d2.disease}.\n"

            f"Q2: Challenge {d1.disease} "
            f"and support {d3.disease}.\n\n"

            "Generate exactly two distinct "
            "discriminatory Yes/No questions."
        )

        # ------------------------------------------
        # Expected disease pairs
        # ------------------------------------------

        expected_pairs = {
            "Q1": (
                d1.disease,
                d2.disease
            ),

            "Q2": (
                d1.disease,
                d3.disease
            )
        }

        blocked_questions = (
            list(asked_questions)
            + list(excluded_questions)
        )

        # ------------------------------------------
        # Generate and validate questions
        # ------------------------------------------

        return self._generate_valid_questions(
            user_prompt=user_prompt,
            expected_pairs=expected_pairs,
            blocked_questions=blocked_questions
        )

    # ==============================================
    # 3. Generate validated output with retries
    # ==============================================

    def _generate_valid_questions(
        self,
        user_prompt: str,
        expected_pairs: dict,
        blocked_questions: List[str]
    ) -> DiscriminatoryQuestionOutput:

        current_prompt = user_prompt

        max_attempts = 3

        last_error = ""

        for attempt in range(max_attempts):

            response = self.generate_structured(
                user_prompt=current_prompt,
                output_schema=DiscriminatoryQuestionOutput
            )

            validation_errors = self._validate_questions(
                response=response,
                expected_pairs=expected_pairs,
                blocked_questions=blocked_questions
            )

            if not validation_errors:

                # Keep output order consistent.

                response.questions.sort(
                    key=lambda item: item.question_id
                )

                # Restore canonical disease names.

                for candidate in response.questions:

                    leading, alternative = (
                        expected_pairs[
                            candidate.question_id
                        ]
                    )

                    candidate.leading_disease = leading

                    candidate.alternative_disease = alternative

                    candidate.question = (
                        candidate.question.strip()
                    )

                return response

            last_error = "\n".join(
                validation_errors
            )

            current_prompt = (
                f"{user_prompt}\n\n"

                "Your previous output failed "
                "validation.\n\n"

                "Rejected Output:\n"
                f"{response.model_dump_json(indent=2)}\n\n"

                "Validation Errors:\n"
                f"{last_error}\n\n"

                "Correct these errors and generate "
                "two valid discriminatory Yes/No "
                "questions."
            )

        raise RuntimeError(
            "DiscriminatoryQuestionAgent failed "
            "to generate valid questions after "
            f"{max_attempts} attempts.\n"
            f"Last validation errors:\n{last_error}"
        )

    # ==============================================
    # 4. Validate discriminatory questions
    # ==============================================

    def _validate_questions(
        self,
        response: DiscriminatoryQuestionOutput,
        expected_pairs: dict,
        blocked_questions: List[str]
    ) -> List[str]:

        errors = []

        normalized_blocked_questions = {
            QuestionAgent._normalize_question(
                question
            )

            for question in blocked_questions
        }

        generated_questions = set()

        for candidate in response.questions:

            question_id = candidate.question_id

            question_text = candidate.question.strip()

            # --------------------------------------
            # Validate question ID
            # --------------------------------------

            if question_id not in expected_pairs:

                errors.append(
                    f"Invalid question ID: "
                    f"{question_id}"
                )

                continue

            # --------------------------------------
            # Validate disease comparison
            # --------------------------------------

            expected_leading, expected_alternative = (
                expected_pairs[question_id]
            )

            actual_leading = (
                self._normalize_disease(
                    candidate.leading_disease or ""
                )
            )

            actual_alternative = (
                self._normalize_disease(
                    candidate.alternative_disease or ""
                )
            )

            if actual_leading != self._normalize_disease(
                expected_leading
            ):

                errors.append(
                    f"{question_id}: Incorrect "
                    "leading diagnosis"
                )

            if actual_alternative != self._normalize_disease(
                expected_alternative
            ):

                errors.append(
                    f"{question_id}: Incorrect "
                    "alternative diagnosis"
                )

            # --------------------------------------
            # Validate binary question format
            # --------------------------------------

            if not QuestionAgent.is_binary_question(
                question_text
            ):

                errors.append(
                    f"{question_id}: Question must "
                    "be answerable with Yes or No"
                )

            # --------------------------------------
            # Normalize question text
            # --------------------------------------

            normalized_question = (
                QuestionAgent._normalize_question(
                    question_text
                )
            )

            # --------------------------------------
            # Prevent repeated questions
            # --------------------------------------

            if (
                normalized_question
                in normalized_blocked_questions
            ):

                errors.append(
                    f"{question_id}: Question "
                    "duplicates an existing question"
                )

            # --------------------------------------
            # Prevent duplicate candidates
            # --------------------------------------

            if (
                normalized_question
                in generated_questions
            ):

                errors.append(
                    f"{question_id}: Duplicate "
                    "candidate question"
                )

            generated_questions.add(
                normalized_question
            )

        return errors

    # ==============================================
    # 5. Normalize disease names
    # ==============================================

    @staticmethod
    def _normalize_disease(
        disease: str
    ) -> str:

        return " ".join(
            disease.strip().casefold().split()
        )
