
# agents/patient_agent.py

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient
from schemas import PatientResponse


class PatientAgent(BaseAgent):

    # ==============================================
    # 1. Initialize the Patient Agent
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient,
        case_description: str
    ):

        super().__init__(
            name="PatientAgent",
            llm_client=llm_client,
            prompt_file="patient_prompt.txt"
        )

        if not case_description.strip():
            raise ValueError(
                "Patient case description cannot be empty."
            )

        self.case_description = case_description

    # ==============================================
    # 2. Answer a physician's question
    # ==============================================

    def answer_question(
        self,
        question: str
    ) -> PatientResponse:

        if not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        user_prompt = (
            "Patient Case Description:\n"
            "-------------------------\n"
            f"{self.case_description}\n"
            "-------------------------\n\n"

            "Physician's Question:\n"
            f"{question}\n\n"

            "Answer the physician's question using "
            "only the provided patient case description."
        )

        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=PatientResponse
        )

        return response

    # ==============================================
    # 3. Assign a new patient case
    # ==============================================

    def set_case(
        self,
        case_description: str
    ) -> None:

        if not case_description.strip():
            raise ValueError(
                "Patient case description cannot be empty."
            )

        self.case_description = case_description
