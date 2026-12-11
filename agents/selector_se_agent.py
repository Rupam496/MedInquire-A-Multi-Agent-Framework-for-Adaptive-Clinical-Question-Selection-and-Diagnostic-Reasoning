
# agents/selector_se_agent.py

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient

from config import (
    SPECIALISTS,
    TOP_K_DIAGNOSES
)

from schemas import (
    ClinicalSummary,
    DiagnosisOutput,
    SpecialistEnsembleOutput
)


class SelectorSEAgent(BaseAgent):

    # ==========================================
    # 1. Initialize Selector-SE Agent
    # ==========================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="SelectorSEAgent",
            llm_client=llm_client,
            prompt_file="selector_se_prompt.txt"
        )

    # ==========================================
    # 2. Select top candidate diagnoses
    # ==========================================

    def select(
        self,
        clinical_summary: ClinicalSummary,
        ensemble_output: SpecialistEnsembleOutput
    ) -> DiagnosisOutput:

        # Validate clinical summary
        if not clinical_summary.summary.strip():

            raise ValueError(
                "Clinical summary cannot be empty."
            )

        # ======================================
        # 3. Validate ensemble input
        # ======================================

        reports = ensemble_output.specialist_predictions

        expected = [
            "General Physician",
            *SPECIALISTS
        ]

        if sorted(
            r.specialty for r in reports
        ) != sorted(expected):

            raise ValueError(
                "Expected one report from each "
                "configured physician."
            )

        # Collect all candidate disease names
        candidates = {

            d.disease.strip().casefold()

            for report in reports
            for d in report.predictions

        }

        if len(candidates) < TOP_K_DIAGNOSES:

            raise ValueError(
                "Not enough distinct candidate names."
            )

        # ======================================
        # 4. Construct the user prompt
        # ======================================

        user_prompt = (
            "Clinical Summary:\n"
            f"{clinical_summary.summary}\n\n"

            "Physician Reports:\n"
            f"{ensemble_output.model_dump_json()}\n\n"

            f"Select exactly {TOP_K_DIAGNOSES} "
            "distinct diagnoses from the supplied "
            "candidates. Use their exact disease "
            "names. Reassess confidence and "
            "explain the clinical reasoning."
        )

        # ======================================
        # 5. Generate consolidated predictions
        # ======================================

        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=DiagnosisOutput
        )

        # ======================================
        # 6. Validate selected diagnoses
        # ======================================

        names = [
            d.disease.strip().casefold()

            for d in response.predictions
        ]

        # Prevent exact duplicate predictions
        if len(set(names)) != TOP_K_DIAGNOSES:

            raise ValueError(
                "Selector returned duplicate "
                "disease names."
            )

        # Ensure selected diagnoses exist
        # in the original ensemble candidates
        if not set(names).issubset(candidates):

            raise ValueError(
                "Selector returned a disease "
                "outside the candidates."
            )

        return response
