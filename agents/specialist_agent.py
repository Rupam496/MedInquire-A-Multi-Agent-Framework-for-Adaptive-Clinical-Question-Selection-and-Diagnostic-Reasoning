
# agents/specialist_agent.py

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient

from config import (
    SPECIALISTS,
    TOP_K_DIAGNOSES
)

from schemas import (
    ClinicalSummary,
    DiagnosisOutput,
    SpecialistOutput
)


class SpecialistAgent(BaseAgent):

    # ==========================================
    # 1. Initialize specialist
    # ==========================================

    def __init__(
        self,
        llm_client: LLMClient,
        specialty: str
    ):

        if specialty not in SPECIALISTS:

            raise ValueError(
                f"Unsupported specialty: {specialty}"
            )

        super().__init__(
            name=f"{specialty}Agent",
            llm_client=llm_client,
            prompt_file="specialist_prompt.txt"
        )

        self.specialty = specialty

        # Dynamically assign medical specialty
        self.system_prompt = self.system_prompt.format(
            specialty=self.specialty
        )

    # ==========================================
    # 2. Generate specialist predictions
    # ==========================================

    def diagnose(
        self,
        clinical_summary: ClinicalSummary
    ) -> SpecialistOutput:

        if not clinical_summary.summary.strip():

            raise ValueError(
                "Clinical summary cannot be empty."
            )

        user_prompt = (
            f"Medical specialty: {self.specialty}\n\n"

            "Clinical Summary:\n"
            f"{clinical_summary.summary}\n\n"

            f"Generate exactly {TOP_K_DIAGNOSES} "
            "distinct candidate diagnoses with "
            "independent confidence scores "
            "and reasoning."
        )

        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=DiagnosisOutput
        )

        return SpecialistOutput(
            specialty=self.specialty,
            predictions=response.predictions
        )
