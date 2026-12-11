
# agents/evidence_gap_agent.py

from typing import Optional

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient

from schemas import (
    ClinicalSummary,
    DiagnosisOutput,
    EvidenceGapOutput
)

from config import (
    MAX_TURNS,
    SPECIALIST_ACTIVATION_TURN
)


class EvidenceGapAgent(BaseAgent):

    # ==============================================
    # 1. Initialize the Evidence Gap Agent
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="EvidenceGapAgent",
            llm_client=llm_client,
            prompt_file="evidence_gap_prompt.txt"
        )

    # ==============================================
    # 2. Identify missing clinical evidence
    # ==============================================

    def identify_gaps(
        self,
        turn_number: int,
        clinical_summary: ClinicalSummary,
        predictions: Optional[
            DiagnosisOutput
        ] = None
    ) -> EvidenceGapOutput:

        # Validate turn number
        if not 1 <= turn_number <= MAX_TURNS:

            raise ValueError(
                f"Invalid consultation turn: "
                f"{turn_number}"
            )

        # Validate clinical summary
        if not clinical_summary.summary.strip():

            raise ValueError(
                "Clinical summary cannot be empty."
            )

        # ==========================================
        # Mode 1: General evidence gap analysis
        # ==========================================

        if turn_number < SPECIALIST_ACTIVATION_TURN:

            return self._identify_general_gaps(
                clinical_summary=clinical_summary
            )

        # ==========================================
        # Mode 2: Differential evidence gap analysis
        # ==========================================

        if predictions is None:

            raise ValueError(
                "Diagnostic predictions are required "
                "after specialist activation."
            )

        return self._identify_differential_gaps(
            clinical_summary=clinical_summary,
            predictions=predictions
        )

    # ==============================================
    # 3. General evidence gaps
    # ==============================================

    def _identify_general_gaps(
        self,
        clinical_summary: ClinicalSummary
    ) -> EvidenceGapOutput:

        user_prompt = (
            "Current Mode: GENERAL EVIDENCE "
            "GAP ANALYSIS\n\n"

            "Clinical Summary:\n"
            "-------------------------\n"
            f"{clinical_summary.summary}\n"
            "-------------------------\n\n"

            "Identify up to three important missing "
            "pieces of general clinical information.\n\n"

            "Do not introduce diagnosis-specific "
            "hypotheses.\n"

            "The diagnosis_specific_gaps field "
            "must be an empty list."
        )

        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=EvidenceGapOutput
        )

        # Programmatic enforcement:
        # No diagnosis-specific gaps in phase 1.
        return EvidenceGapOutput(
            general_gaps=response.general_gaps,
            diagnosis_specific_gaps=[]
        )

    # ==============================================
    # 4. Differential evidence gaps
    # ==============================================

    def _identify_differential_gaps(
        self,
        clinical_summary: ClinicalSummary,
        predictions: DiagnosisOutput
    ) -> EvidenceGapOutput:

        # Convert diagnostic predictions to JSON
        diagnosis_json = (
            predictions.model_dump_json()
        )

        user_prompt = (
            "Current Mode: DIFFERENTIAL EVIDENCE "
            "GAP ANALYSIS\n\n"

            "Clinical Summary:\n"
            "-------------------------\n"
            f"{clinical_summary.summary}\n"
            "-------------------------\n\n"

            "Current Candidate Diagnoses:\n"
            f"{diagnosis_json}\n\n"

            "Identify up to three general evidence "
            "gaps and up to three diagnosis-specific "
            "evidence gaps.\n\n"

            "Prioritize missing evidence that could "
            "support, contradict, or distinguish "
            "the current candidate diagnoses.\n\n"

            "For diagnosis-specific gaps, use the "
            "exact disease names provided in the "
            "candidate diagnoses."
        )

        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=EvidenceGapOutput
        )

        # Ensure diagnosis-specific gaps refer only
        # to the supplied candidate diagnoses.

        valid_diseases = {
            diagnosis.disease.strip().casefold():
            diagnosis.disease
            for diagnosis in predictions.predictions
        }

        validated_gaps = []

        for gap in response.diagnosis_specific_gaps:

            normalized_disease = (
                gap.disease.strip().casefold()
            )

            if normalized_disease in valid_diseases:

                validated_gaps.append(
                    gap.model_copy(
                        update={
                            "disease": valid_diseases[
                                normalized_disease
                            ]
                        }
                    )
                )

        return EvidenceGapOutput(
            general_gaps=response.general_gaps,
            diagnosis_specific_gaps=validated_gaps
        )
