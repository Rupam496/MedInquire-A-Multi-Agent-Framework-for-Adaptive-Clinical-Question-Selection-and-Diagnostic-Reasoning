
# core/llm_client.py

import json
import time
import re

from typing import Type, TypeVar

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError
)

from pydantic import BaseModel, ValidationError

from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    LLM_MODEL,
    TEMPERATURE,
    MAX_TOKENS
)


T = TypeVar("T", bound=BaseModel)


class LLMClient:

    # ==============================================
    # 1. Initialize the LLM Client
    # ==============================================

    def __init__(self, model: str = LLM_MODEL):

        if not OPENROUTER_API_KEY:
            raise ValueError(
                "OpenRouter API key is missing. "
                "Please check your .env file."
            )

        self.model = model

        self.client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
            timeout=60.0,
            max_retries=0
        )

        self.max_retries = 3
        self.retry_delay = 2

        # Usage tracking
        self.total_requests = 0
        self.successful_requests = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0

    # ==============================================
    # 2. Send a request to the LLM
    # ==============================================

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        for attempt in range(self.max_retries):

            try:

                self.total_requests += 1

                response = self.client.chat.completions.create(
                    model=self.model,

                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": user_prompt
                        }
                    ],

                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS
                )

                self.successful_requests += 1

                # Record token consumption
                self._update_usage(response)

                if not response.choices:
                    raise RuntimeError(
                        "LLM returned no choices."
                    )

                choice = response.choices[0]

                if choice.finish_reason == "length":
                    raise RuntimeError(
                        "LLM response was truncated. "
                        "Check MAX_TOKENS."
                    )

                content = choice.message.content

                if not content or not content.strip():
                    raise RuntimeError(
                        "LLM returned an empty response."
                    )

                return content.strip()

            except APIStatusError as error:

                retryable = (
                    error.status_code in (408, 409, 429)
                    or error.status_code >= 500
                )

                if not retryable:
                    raise

                if attempt == self.max_retries - 1:
                    raise

            except APIConnectionError:

                if attempt == self.max_retries - 1:
                    raise

            # Exponential backoff
            time.sleep(
                self.retry_delay * (2 ** attempt)
            )

        raise RuntimeError("LLM request failed.")

    # ==============================================
    # 3. Generate a structured response
    # ==============================================

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: Type[T]
    ) -> T:

        schema_json = json.dumps(
            output_schema.model_json_schema(),
            indent=2
        )

        structured_system_prompt = (
            f"{system_prompt}\n\n"
            "Return only a valid JSON object.\n"
            "Do not include markdown code fences.\n"
            "Do not include explanations outside JSON.\n"
            "Follow the provided JSON schema exactly.\n\n"
            f"JSON Schema:\n{schema_json}"
        )

        current_user_prompt = user_prompt
        last_error = None

        for attempt in range(self.max_retries):

            response = self.generate(
                system_prompt=structured_system_prompt,
                user_prompt=current_user_prompt
            )

            try:

                parsed_response = self._extract_json(
                    response
                )

                validated_response = (
                    output_schema.model_validate(
                        parsed_response
                    )
                )

                return validated_response

            except (
                json.JSONDecodeError,
                ValidationError,
                ValueError
            ) as error:

                last_error = error

                current_user_prompt = (
                    f"{user_prompt}\n\n"
                    "Your previous response did not "
                    "satisfy the required JSON schema.\n"
                    "Regenerate the response using "
                    "valid JSON and the required fields."
                )

        raise RuntimeError(
            f"Failed to generate valid "
            f"{output_schema.__name__} output "
            f"after {self.max_retries} attempts."
        ) from last_error

    # ==============================================
    # 4. Extract JSON from LLM response
    # ==============================================

    @staticmethod
    def _extract_json(response: str) -> dict:

        response = response.strip()

        # Remove Markdown code fences
        response = re.sub(
            r"^```(?:json)?\s*",
            "",
            response,
            flags=re.IGNORECASE
        )

        response = re.sub(
            r"\s*```$",
            "",
            response
        )

        response = response.strip()

        parsed = json.loads(response)

        if not isinstance(parsed, dict):
            raise ValueError(
                "Expected a JSON object."
            )

        return parsed

    # ==============================================
    # 5. Update token consumption
    # ==============================================

    def _update_usage(self, response):

        if response.usage is not None:

            self.total_prompt_tokens += (
                response.usage.prompt_tokens or 0
            )

            self.total_completion_tokens += (
                response.usage.completion_tokens or 0
            )

            self.total_tokens += (
                response.usage.total_tokens or 0
            )

    # ==============================================
    # 6. Retrieve usage statistics
    # ==============================================

    def get_usage(self) -> dict:

        return {
            "model": self.model,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": (
                self.total_completion_tokens
            ),
            "total_tokens": self.total_tokens
        }

    # ==============================================
    # 7. Reset usage statistics
    # ==============================================

    def reset_usage(self):

        self.total_requests = 0
        self.successful_requests = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
