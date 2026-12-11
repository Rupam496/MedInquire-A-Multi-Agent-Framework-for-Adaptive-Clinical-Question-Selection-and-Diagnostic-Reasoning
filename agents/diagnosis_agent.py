
# agents/diagnosis_agent.py

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient

from schemas import (
    ClinicalSummary,
    DiagnosisOutput
)

from config import TOP_K_DIAGNOSES


class DiagnosisAgent(BaseAgent):

    # ==============================================
    # 1. Initialize the Diagnosis Agent
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="DiagnosisAgent",
            llm_client=llm_client,
            prompt_file="diagnosis_prompt.txt"
        )

    # ==============================================
    # 2. Generate candidate diagnoses
    # ==============================================

    def diagnose(
        self,
        clinical_summary: ClinicalSummary
    ) -> DiagnosisOutput:

        if not clinical_summary.summary.strip():

            raise ValueError(
                "Clinical summary cannot be empty."
            )

        # Construct the user prompt
        user_prompt = (
            "Current Clinical Summary:\n"
            "-------------------------\n"
            f"{clinical_summary.summary}\n"
            "-------------------------\n\n"

            f"Generate exactly {TOP_K_DIAGNOSES} "
            "distinct candidate diagnoses based on "
            "the available clinical evidence.\n\n"

            "For each diagnosis, provide its disease "
            "name, independent confidence score "
            "between 0 and 100, and concise clinical "
            "reasoning.\n\n"

            "Consider both supporting and "
            "contradictory evidence. Express "
            "appropriate uncertainty when "
            "important information is missing."
        )

        # Generate validated diagnostic predictions
        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=DiagnosisOutput
        )

        return response
