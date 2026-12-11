
# agents/summarizer_agent.py

import json
from typing import List

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient

from schemas import (
    ConversationTurn,
    ClinicalSummary
)


class SummarizerAgent(BaseAgent):

    # ==============================================
    # 1. Initialize the Summarizer Agent
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="SummarizerAgent",
            llm_client=llm_client,
            prompt_file="summarizer_prompt.txt"
        )

    # ==============================================
    # 2. Summarize the complete conversation
    # ==============================================

    def summarize(
        self,
        conversation_history: List[ConversationTurn]
    ) -> ClinicalSummary:

        if not conversation_history:

            raise ValueError(
                "Conversation history cannot be empty."
            )

        # Convert conversation objects to JSON
        conversation_json = json.dumps(
            [
                turn.model_dump()
                for turn in conversation_history
            ],
            indent=2,
            ensure_ascii=False
        )

        current_turn = (
            conversation_history[-1].turn_number
        )

        # Construct the user prompt
        user_prompt = (
            f"Current Consultation Turn: "
            f"{current_turn}\n\n"

            "Complete Conversation History:\n"
            f"{conversation_json}\n\n"

            "Generate a concise and clinically "
            "accurate paragraph summarizing all "
            "the available clinical information."
        )

        # Generate a validated clinical summary
        response = self.generate_structured(
            user_prompt=user_prompt,
            output_schema=ClinicalSummary
        )

        return response
