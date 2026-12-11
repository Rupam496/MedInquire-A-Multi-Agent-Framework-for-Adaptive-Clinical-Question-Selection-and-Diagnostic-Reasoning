
# agents/specialist_ensemble.py

from agents.diagnosis_agent import DiagnosisAgent
from agents.specialist_agent import SpecialistAgent

from core.llm_client import LLMClient

from config import (
    SPECIALISTS,
    SPECIALIST_ACTIVATION_TURN,
    MAX_TURNS
)

from schemas import (
    ClinicalSummary,
    SpecialistOutput,
    SpecialistEnsembleOutput
)


class SpecialistEnsemble:

    # ==========================================
    # 1. Initialize all physicians
    # ==========================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        # General physician
        self.general_physician = DiagnosisAgent(
            llm_client=llm_client
        )

        # Nine specialist physicians
        self.specialists = [

            SpecialistAgent(
                llm_client=llm_client,
                specialty=specialty
            )

            for specialty in SPECIALISTS
        ]

    # ==========================================
    # 2. Run the specialist ensemble
    # ==========================================

    def diagnose(
        self,
        turn_number: int,
        clinical_summary: ClinicalSummary
    ) -> SpecialistEnsembleOutput:

        # Validate activation turn
        if not (
            SPECIALIST_ACTIVATION_TURN
            <= turn_number
            <= MAX_TURNS
        ):

            raise ValueError(
                "Specialist Ensemble is not "
                "active at this turn."
            )

        if not clinical_summary.summary.strip():

            raise ValueError(
                "Clinical summary cannot be empty."
            )

        # ======================================
        # 3. General physician predictions
        # ======================================

        general_output = (
            self.general_physician.diagnose(
                clinical_summary
            )
        )

        results = [

            SpecialistOutput(
                specialty="General Physician",
                predictions=general_output.predictions
            )

        ]

        # ======================================
        # 4. Specialist physician predictions
        # ======================================

        for specialist in self.specialists:

            specialist_output = specialist.diagnose(
                clinical_summary
            )

            results.append(specialist_output)

        # ======================================
        # 5. Return complete ensemble output
        # ======================================

        return SpecialistEnsembleOutput(
            specialist_predictions=results
        )
