
# agents/base_agent.py

from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel

from config import BASE_DIR
from core.llm_client import LLMClient
from schemas import DiagnosisOutput


T = TypeVar("T", bound=BaseModel)


class BaseAgent:

    # ==============================================
    # Independent confidence scoring instructions
    # ==============================================

    CONFIDENCE_INSTRUCTIONS = """
Confidence scoring rules:

1. Assign each diagnosis an independent confidence
   score between 0 and 100.

2. Confidence scores represent your estimated
   confidence in each individual diagnosis based
   on the available clinical evidence.

3. The confidence scores are NOT a probability
   distribution across the candidate diagnoses.

4. The sum of all confidence scores is NOT
   required to equal 100.

5. Do not normalize the confidence scores.

6. Multiple diagnoses may have high confidence
   scores when supported by clinical evidence.

7. Do not inflate confidence when important
   clinical evidence is missing or contradictory.

8. Rank the diagnoses in descending order of
   confidence.

9. Provide evidence-based reasoning for each
   confidence score.

For example, confidence scores of 85, 75 and 60
are valid even though their sum is 220.

Scores that happen to sum to 100 are also valid,
provided they were estimated independently.
"""

    # ==============================================
    # 1. Initialize the Base Agent
    # ==============================================

    def __init__(
        self,
        name: str,
        llm_client: LLMClient,
        prompt_file: str
    ):

        self.name = name
        self.llm_client = llm_client
        self.prompt_file = prompt_file

        self.prompt_dir = BASE_DIR / "prompts"

        self.system_prompt = self.load_prompt(
            prompt_file
        )

    # ==============================================
    # 2. Load prompt from a file
    # ==============================================

    def load_prompt(
        self,
        prompt_file: str
    ) -> str:

        prompt_path = (
            self.prompt_dir / prompt_file
        )

        if not prompt_path.is_file():
            raise FileNotFoundError(
                f"[{self.name}] "
                f"Prompt file not found: {prompt_path}"
            )

        prompt = prompt_path.read_text(
            encoding="utf-8"
        ).strip()

        if not prompt:
            raise ValueError(
                f"[{self.name}] "
                f"Prompt file is empty: {prompt_path}"
            )

        return prompt

    # ==============================================
    # 3. Format prompt using input variables
    # ==============================================

    def format_prompt(
        self,
        template: str,
        **kwargs
    ) -> str:

        try:
            return template.format(**kwargs)

        except KeyError as error:

            raise ValueError(
                f"[{self.name}] "
                f"Missing prompt variable: {error}"
            ) from error

    # ==============================================
    # 4. Generate a normal text response
    # ==============================================

    def generate(
        self,
        user_prompt: str
    ) -> str:

        try:

            return self.llm_client.generate(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt
            )

        except Exception as error:

            raise RuntimeError(
                f"[{self.name}] "
                "Text generation failed."
            ) from error

    # ==============================================
    # 5. Generate a structured response
    # ==============================================

    def generate_structured(
        self,
        user_prompt: str,
        output_schema: Type[T]
    ) -> T:

        system_prompt = self.system_prompt

        # Apply independent confidence instructions
        # only to agents generating diagnoses.

        if issubclass(
            output_schema,
            DiagnosisOutput
        ):

            system_prompt = (
                f"{system_prompt}\n\n"
                f"{self.CONFIDENCE_INSTRUCTIONS}"
            )

        try:

            response = (
                self.llm_client.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    output_schema=output_schema
                )
            )

            # Rank diagnoses without modifying
            # their confidence scores.

            if isinstance(
                response,
                DiagnosisOutput
            ):

                response.predictions.sort(
                    key=lambda diagnosis: diagnosis.conf,
                    reverse=True
                )

            return response

        except Exception as error:

            raise RuntimeError(
                f"[{self.name}] "
                f"Failed to generate "
                f"{output_schema.__name__}."
            ) from error

    # ==============================================
    # 6. Retrieve agent name
    # ==============================================

    def get_name(self) -> str:

        return self.name

    # ==============================================
    # 7. String representation
    # ==============================================

    def __repr__(self) -> str:

        return (
            f"{self.__class__.__name__}("
            f"name='{self.name}', "
            f"model='{self.llm_client.model}')"
        )
