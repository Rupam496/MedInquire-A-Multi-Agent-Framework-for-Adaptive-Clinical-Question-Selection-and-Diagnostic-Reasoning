
# agents/judge_agent.py

import json

from typing import List

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient

from schemas import JudgeOutput


class JudgeAgent(BaseAgent):

    # ==========================================
    # 1. Initialize Judge Agent
    # ==========================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="JudgeAgent",
            llm_client=llm_client,
            prompt_file="judge_prompt.txt"
        )

    # ==========================================
    # 2. Evaluate predicted diagnosis
    # ==========================================

    def judge(
        self,
        predicted_diagnosis: str,
        ground_truth: List[str]
    ) -> JudgeOutput:

        # Validate predicted diagnosis

        if (
            not isinstance(predicted_diagnosis, str)
            or not predicted_diagnosis.strip()
        ):

            raise ValueError(
                "Predicted diagnosis cannot be empty."
            )

        # Validate ground truth

        if (
            not isinstance(ground_truth, list)
            or not ground_truth
            or any(
                not isinstance(label, str)
                or not label.strip()
                for label in ground_truth
            )
        ):

            raise ValueError(
                "Ground truth must be a non-empty "
                "list of non-empty diagnosis labels."
            )

        # ======================================
        # 3. Prepare comparison data
        # ======================================

        payload = {

            "predicted_diagnosis":
                predicted_diagnosis.strip(),

            "ground_truth": [
                label.strip()
                for label in ground_truth
            ]

        }

        # ======================================
        # 4. Construct the user prompt
        # ======================================

        user_prompt = (
            "Diagnosis comparison data (JSON):\n"

            f"{json.dumps(payload, ensure_ascii=False)}"

            "\n\n"

            "Determine whether the predicted "
            "diagnosis is medically equivalent "
            "to a complete reference label."
        )

        # ======================================
        # 5. Generate structured judgment
        # ======================================

        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=JudgeOutput
        )

        return response
