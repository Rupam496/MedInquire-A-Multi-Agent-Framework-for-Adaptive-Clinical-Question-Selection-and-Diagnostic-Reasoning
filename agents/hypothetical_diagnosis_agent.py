
# agents/hypothetical_diagnosis_agent.py

import math

from agents.base_agent import BaseAgent
from agents.question_agent import QuestionAgent

from core.llm_client import LLMClient

from schemas import (
    ClinicalSummary,
    DiagnosisOutput,
    CandidateQuestion,
    HypotheticalDiagnosisOutput
)

from config import (
    TOP_K_DIAGNOSES,
    HYPOTHETICAL_ANSWERS
)


class HypotheticalDiagnosisAgent(BaseAgent):

    # ==============================================
    # 1. Initialize the agent
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="HypotheticalDiagnosisAgent",
            llm_client=llm_client,
            prompt_file="hypothetical_diagnosis_prompt.txt"
        )

    # ==============================================
    # 2. Simulate one hypothetical answer
    # ==============================================

    def simulate_answer(
        self,
        clinical_summary: ClinicalSummary,
        prior_predictions: DiagnosisOutput,
        candidate_question: CandidateQuestion,
        hypothetical_answer: str
    ) -> DiagnosisOutput:

        """
        Generate diagnostic predictions conditioned
        on one hypothetical Yes or No answer.

        This method does not modify the actual
        clinical summary or diagnostic predictions.
        """

        # ------------------------------------------
        # Validate inputs
        # ------------------------------------------

        if clinical_summary is None:

            raise ValueError(
                "Clinical summary is required"
            )

        if not clinical_summary.summary.strip():

            raise ValueError(
                "Clinical summary cannot be empty"
            )

        if prior_predictions is None:

            raise ValueError(
                "Prior diagnostic predictions "
                "are required"
            )

        prior_errors = self._validate_predictions(
            prior_predictions
        )

        if prior_errors:

            raise ValueError(
                "Invalid prior predictions:\n"
                + "\n".join(prior_errors)
            )

        if candidate_question is None:

            raise ValueError(
                "Candidate question is required"
            )

        if not QuestionAgent.is_binary_question(
            candidate_question.question
        ):

            raise ValueError(
                "Candidate question must be "
                "answerable with Yes or No"
            )

        if not isinstance(
            hypothetical_answer,
            str
        ):

            raise ValueError(
                "Hypothetical answer must be a string"
            )

        # Accept case-insensitive Yes/No inputs.

        hypothetical_answer = (
            hypothetical_answer.strip().capitalize()
        )

        if hypothetical_answer not in HYPOTHETICAL_ANSWERS:

            raise ValueError(
                "Hypothetical answer must be "
                "'Yes' or 'No'"
            )

        # ------------------------------------------
        # Prepare the prior diagnostic predictions
        # ------------------------------------------

        ranked_prior_predictions = (
            prior_predictions.model_copy(
                deep=True
            )
        )

        ranked_prior_predictions.predictions.sort(
            key=lambda item: item.conf,
            reverse=True
        )

        prior_diagnosis_json = (
            ranked_prior_predictions.model_dump_json(
                indent=2
            )
        )

        # ------------------------------------------
        # Construct the simulation prompt
        # ------------------------------------------

        user_prompt = (
            "Current Clinical Summary:\n"
            f"{clinical_summary.summary}\n\n"

            "Current Diagnostic Predictions:\n"
            f"{prior_diagnosis_json}\n\n"

            "Candidate Clinical Question:\n"
            f"{candidate_question.question}\n\n"

            "Hypothetical Patient Answer:\n"
            f"{hypothetical_answer}\n\n"

            "IMPORTANT:\n"

            "The answer above is hypothetical. "
            "It has not been obtained from the "
            "actual patient.\n\n"

            "Using the current clinical information "
            "and the assumed answer, generate a new "
            "differential diagnosis containing exactly "
            "three distinct diseases, independent "
            "confidence scores between 0 and 100, "
            "and diagnostic reasoning.\n\n"

            "You may retain or replace previous "
            "candidate diagnoses based on the "
            "hypothetical evidence."
        )

        # ------------------------------------------
        # Generate and validate predictions
        # ------------------------------------------

        return self._generate_valid_predictions(
            user_prompt=user_prompt
        )

    # ==============================================
    # 3. Simulate both hypothetical outcomes
    # ==============================================

    def simulate_question(
        self,
        clinical_summary: ClinicalSummary,
        prior_predictions: DiagnosisOutput,
        candidate_question: CandidateQuestion
    ) -> HypotheticalDiagnosisOutput:

        """
        Evaluate both hypothetical answers for
        one candidate question.

        Nominal LLM calls:

            Yes simulation: 1
            No simulation:  1

        Total: 2 calls per candidate question.
        """

        # ------------------------------------------
        # Hypothetical Yes
        # ------------------------------------------

        yes_predictions = self.simulate_answer(
            clinical_summary=clinical_summary,
            prior_predictions=prior_predictions,
            candidate_question=candidate_question,
            hypothetical_answer="Yes"
        )

        # ------------------------------------------
        # Hypothetical No
        # ------------------------------------------

        no_predictions = self.simulate_answer(
            clinical_summary=clinical_summary,
            prior_predictions=prior_predictions,
            candidate_question=candidate_question,
            hypothetical_answer="No"
        )

        # ------------------------------------------
        # Combine both simulations
        # ------------------------------------------

        return HypotheticalDiagnosisOutput(
            question_id=candidate_question.question_id,
            yes_predictions=yes_predictions,
            no_predictions=no_predictions
        )

    # ==============================================
    # 4. Generate validated predictions
    # ==============================================

    def _generate_valid_predictions(
        self,
        user_prompt: str
    ) -> DiagnosisOutput:

        """
        Generate predictions and retry if semantic
        validation fails.
        """

        max_attempts = 3

        current_prompt = user_prompt

        last_errors = []

        for attempt in range(max_attempts):

            response = self.generate_structured(
                user_prompt=current_prompt,
                output_schema=DiagnosisOutput
            )

            validation_errors = (
                self._validate_predictions(
                    response
                )
            )

            if not validation_errors:

                response.predictions.sort(
                    key=lambda item: item.conf,
                    reverse=True
                )

                return response

            last_errors = validation_errors

            error_report = "\n".join(
                validation_errors
            )

            current_prompt = (
                f"{user_prompt}\n\n"

                "Your previous diagnostic output "
                "failed validation.\n\n"

                "Rejected Output:\n"
                f"{response.model_dump_json(indent=2)}\n\n"

                "Validation Errors:\n"
                f"{error_report}\n\n"

                "Correct the errors and generate "
                "exactly three distinct diagnoses "
                "with valid confidence scores."
            )

        raise RuntimeError(
            "HypotheticalDiagnosisAgent failed "
            "to generate valid predictions after "
            f"{max_attempts} attempts.\n"
            "Last validation errors:\n"
            + "\n".join(last_errors)
        )

    # ==============================================
    # 5. Validate diagnostic predictions
    # ==============================================

    @staticmethod
    def _validate_predictions(
        predictions: DiagnosisOutput
    ) -> list[str]:

        errors = []

        if (
            len(predictions.predictions)
            != TOP_K_DIAGNOSES
        ):

            errors.append(
                f"Exactly {TOP_K_DIAGNOSES} "
                "diagnostic predictions are required"
            )

        normalized_diseases = set()

        confidence_scores = []

        for diagnosis in predictions.predictions:

            # --------------------------------------
            # Validate disease name
            # --------------------------------------

            normalized_disease = " ".join(
                diagnosis.disease.strip()
                .casefold().split()
            )

            if not normalized_disease:

                errors.append(
                    "Disease name cannot be empty"
                )

            if normalized_disease in normalized_diseases:

                errors.append(
                    "Duplicate disease detected: "
                    f"{diagnosis.disease}"
                )

            normalized_diseases.add(
                normalized_disease
            )

            # --------------------------------------
            # Validate confidence score
            # --------------------------------------

            confidence = diagnosis.conf

            if (
                not math.isfinite(confidence)
                or confidence < 0
                or confidence > 100
            ):

                errors.append(
                    "Invalid confidence score for "
                    f"{diagnosis.disease}"
                )

            else:

                confidence_scores.append(
                    confidence
                )

            # --------------------------------------
            # Validate diagnostic reasoning
            # --------------------------------------

            if not diagnosis.reason.strip():

                errors.append(
                    "Diagnostic reasoning cannot "
                    f"be empty for {diagnosis.disease}"
                )

        # ------------------------------------------
        # Prevent division by zero during scoring
        # ------------------------------------------

        if sum(confidence_scores) <= 0:

            errors.append(
                "Total diagnostic confidence "
                "must be greater than zero"
            )

        return errors
