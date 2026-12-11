
# agents/question_agent.py

import json
import re

from typing import List, Optional

from agents.base_agent import BaseAgent
from core.llm_client import LLMClient

from schemas import (
    Question,
    ClinicalSummary,
    DiagnosisOutput,
    EvidenceGapOutput
)

from config import (
    FIRST_QUESTION,
    MAX_TURNS,
    SPECIALIST_ACTIVATION_TURN,
    HYBRID_ACTIVATION_TURN
)


class QuestionAgent(BaseAgent):

    # ==============================================
    # 1. Binary question instructions
    # ==============================================

    BINARY_QUESTION_INSTRUCTIONS = """
ADDITIONAL QUESTION REQUIREMENTS:

1. Generate exactly one clinical question that
   can be answered with Yes or No.

2. Ask about only one clinical finding,
   symptom, risk factor, or historical fact.

3. Do not generate open-ended questions.

4. Do not generate compound questions containing
   multiple independent clinical findings.

5. Do not generate either-or questions that
   require choosing between multiple options.

6. Do not repeat previously asked questions.

7. Do not ask about information that has already
   been established in the clinical summary.

8. Preserve the original evidence-gap-guided
   questioning strategy.

9. Do not assume that an unknown clinical
   finding is absent.

10. Do not explicitly reveal suspected diagnoses
    merely to confirm them.

11. Do not request new diagnostic tests or
    investigations.

12. The question must end with a question mark.

Examples of acceptable questions:

- Have you experienced fever recently?
- Did the pain begin suddenly?
- Does the pain worsen during movement?
- Have you experienced unexplained weight loss?
- Is the pain continuous?

Examples of unacceptable questions:

- When did the symptoms begin?
- Describe your medical history.
- Where is the pain located?
- Do you have fever or nausea?
- Is your pain sharp or dull?

Return only the required structured question output.
"""

    # ==============================================
    # 2. Initialize the Question Agent
    # ==============================================

    def __init__(
        self,
        llm_client: LLMClient
    ):

        super().__init__(
            name="QuestionAgent",
            llm_client=llm_client,
            prompt_file="question_prompt.txt"
        )

        # Load both original questioning prompts

        self.general_prompt = self.system_prompt

        self.differential_prompt = self.load_prompt(
            "differential_question_prompt.txt"
        )

    # ==============================================
    # 3. Generate the next clinical question
    # ==============================================

    def generate_question(
        self,
        turn_number: int,
        clinical_summary: Optional[
            ClinicalSummary
        ] = None,
        asked_questions: Optional[
            List[str]
        ] = None,
        evidence_gaps: Optional[
            EvidenceGapOutput
        ] = None,
        predictions: Optional[
            DiagnosisOutput
        ] = None,
        binary_only: bool = False
    ) -> Question:

        # Validate consultation turn

        if not 1 <= turn_number <= MAX_TURNS:

            raise ValueError(
                f"Invalid consultation turn: "
                f"{turn_number}"
            )

        # ==========================================
        # Mode 1: First question
        # ==========================================

        if turn_number == 1:

            return Question(
                question=FIRST_QUESTION
            )

        # Validate inputs for subsequent turns

        if clinical_summary is None:

            raise ValueError(
                "Clinical summary is required "
                "after the first turn."
            )

        if asked_questions is None:

            asked_questions = []

        if evidence_gaps is None:

            evidence_gaps = EvidenceGapOutput()

        # Enable binary instructions only after
        # the configured hybrid activation turn.

        binary_only = (
            binary_only
            and turn_number >= HYBRID_ACTIVATION_TURN
        )

        # ==========================================
        # Mode 2: General questioning
        # ==========================================

        differential_available = (
            turn_number >= SPECIALIST_ACTIVATION_TURN
            and predictions is not None
        )

        if not differential_available:

            return self._generate_general_question(
                turn_number=turn_number,
                clinical_summary=clinical_summary,
                asked_questions=asked_questions,
                evidence_gaps=evidence_gaps,
                binary_only=binary_only
            )

        # ==========================================
        # Mode 3: Differential questioning
        # ==========================================

        return self._generate_differential_question(
            turn_number=turn_number,
            clinical_summary=clinical_summary,
            asked_questions=asked_questions,
            evidence_gaps=evidence_gaps,
            predictions=predictions,
            binary_only=binary_only
        )

    # ==============================================
    # 4. General questioning
    # ==============================================

    def _generate_general_question(
        self,
        turn_number: int,
        clinical_summary: ClinicalSummary,
        asked_questions: List[str],
        evidence_gaps: EvidenceGapOutput,
        binary_only: bool = False
    ) -> Question:

        # Restore original general system prompt

        self.system_prompt = self.general_prompt

        # Add binary instructions only when
        # hybrid questioning is requested.

        if binary_only:

            self.system_prompt += (
                "\n\n"
                + self.BINARY_QUESTION_INSTRUCTIONS
            )

        # Only general evidence gaps are included

        general_gaps = json.dumps(
            evidence_gaps.general_gaps,
            indent=2,
            ensure_ascii=False
        )

        previous_questions = json.dumps(
            asked_questions,
            indent=2,
            ensure_ascii=False
        )

        user_prompt = (
            f"Current Turn: {turn_number}\n"
            f"Maximum Turns: {MAX_TURNS}\n"
            f"Remaining Turns Including Current Turn: "
            f"{MAX_TURNS - turn_number + 1}\n\n"

            "Clinical Summary:\n"
            f"{clinical_summary.summary}\n\n"

            "Previously Asked Questions:\n"
            f"{previous_questions}\n\n"

            "General Evidence Gaps:\n"
            f"{general_gaps}\n\n"

            "Generate the next most useful "
            "general clinical question."
        )

        if binary_only:

            user_prompt += (
                "\n\nGenerate a single question "
                "that can be answered with Yes or No."
            )

        return self._generate_unique_question(
            user_prompt=user_prompt,
            asked_questions=asked_questions
        )

    # ==============================================
    # 5. Differential questioning
    # ==============================================

    def _generate_differential_question(
        self,
        turn_number: int,
        clinical_summary: ClinicalSummary,
        asked_questions: List[str],
        evidence_gaps: EvidenceGapOutput,
        predictions: DiagnosisOutput,
        binary_only: bool = False
    ) -> Question:

        # Restore original differential system prompt

        self.system_prompt = self.differential_prompt

        # Add binary instructions only when
        # hybrid questioning is requested.

        if binary_only:

            self.system_prompt += (
                "\n\n"
                + self.BINARY_QUESTION_INSTRUCTIONS
            )

        previous_questions = json.dumps(
            asked_questions,
            indent=2,
            ensure_ascii=False
        )

        diagnosis_json = predictions.model_dump_json(
            indent=2
        )

        evidence_gap_json = (
            evidence_gaps.model_dump_json(
                indent=2
            )
        )

        user_prompt = (
            f"Current Turn: {turn_number}\n"
            f"Maximum Turns: {MAX_TURNS}\n"
            f"Remaining Turns Including Current Turn: "
            f"{MAX_TURNS - turn_number + 1}\n\n"

            "Clinical Summary:\n"
            f"{clinical_summary.summary}\n\n"

            "Previously Asked Questions:\n"
            f"{previous_questions}\n\n"

            "Current Candidate Diagnoses:\n"
            f"{diagnosis_json}\n\n"

            "Evidence Gap Report:\n"
            f"{evidence_gap_json}\n\n"

            "Generate the next most useful question "
            "for distinguishing between the "
            "candidate diagnoses."
        )

        if binary_only:

            user_prompt += (
                "\n\nGenerate a single question "
                "that can be answered with Yes or No."
            )

        return self._generate_unique_question(
            user_prompt=user_prompt,
            asked_questions=asked_questions
        )

    # ==============================================
    # 6. Binary question generation
    # ==============================================

    def generate_binary_question(
        self,
        turn_number: int,
        clinical_summary: Optional[
            ClinicalSummary
        ] = None,
        asked_questions: Optional[
            List[str]
        ] = None,
        evidence_gaps: Optional[
            EvidenceGapOutput
        ] = None,
        predictions: Optional[
            DiagnosisOutput
        ] = None
    ) -> Question:

        """
        Generate candidate Q3 using the existing
        MeDxAgent evidence-gap-guided approach.

        The generated question must be answerable
        with Yes or No.
        """

        if not (
            HYBRID_ACTIVATION_TURN
            <= turn_number
            <= MAX_TURNS
        ):

            raise ValueError(
                "Invalid turn for binary questioning: "
                f"{turn_number}"
            )

        if clinical_summary is None:

            raise ValueError(
                "Clinical summary is required "
                "for binary questioning."
            )

        # Copy the original question history to
        # prevent modification of consultation state.

        excluded_questions = list(
            asked_questions or []
        )

        max_attempts = 3

        for attempt in range(max_attempts):

            question_output = self.generate_question(
                turn_number=turn_number,
                clinical_summary=clinical_summary,
                asked_questions=excluded_questions.copy(),
                evidence_gaps=evidence_gaps,
                predictions=predictions,
                binary_only=True
            )

            question_text = (
                question_output.question.strip()
            )

            if self.is_binary_question(
                question_text
            ):

                question_output.question = question_text

                return question_output

            # Avoid generating the same rejected
            # question in the next attempt.

            excluded_questions.append(
                question_text
            )

        raise ValueError(
            "QuestionAgent failed to generate "
            "a valid binary question after "
            f"{max_attempts} attempts."
        )

    # ==============================================
    # 7. Binary question validation
    # ==============================================

    @staticmethod
    def is_binary_question(
        question: str
    ) -> bool:

        """
        Perform basic structural validation of
        Yes/No questions.

        This is a heuristic validator, not a
        complete semantic or clinical validator.
        """

        if not question or not question.strip():

            return False

        normalized_question = " ".join(
            question.strip().casefold().split()
        )

        # Require exactly one question mark
        # at the end of the question.

        if not normalized_question.endswith("?"):

            return False

        if normalized_question.count("?") != 1:

            return False

        # Common Yes/No question starters.

        binary_starters = (
            "is ",
            "are ",
            "am ",
            "was ",
            "were ",
            "do ",
            "does ",
            "did ",
            "have ",
            "has ",
            "had ",
            "can ",
            "could ",
            "would ",
            "will ",
            "should ",
            "may ",
            "might ",
            "must "
        )

        if not normalized_question.startswith(
            binary_starters
        ):

            return False

        # Conservatively reject either-or questions.
        # Example: Is your pain sharp or dull?

        if re.search(
            r"\bor\b",
            normalized_question
        ):

            return False

        # Conservatively reject possible compound
        # questions containing independent findings.
        # Example: Do you have fever and nausea?

        if re.search(
            r"\band\b",
            normalized_question
        ):

            return False

        return True

    # ==============================================
    # 8. Prevent repeated questions
    # ==============================================

    def _generate_unique_question(
        self,
        user_prompt: str,
        asked_questions: List[str]
    ) -> Question:

        previous_questions = {
            self._normalize_question(question)
            for question in asked_questions
        }

        current_prompt = user_prompt

        max_attempts = 3

        for attempt in range(max_attempts):

            response = self.generate_structured(
                user_prompt=current_prompt,
                output_schema=Question
            )

            response.question = (
                response.question.strip()
            )

            normalized_question = (
                self._normalize_question(
                    response.question
                )
            )

            if (
                normalized_question
                and normalized_question
                not in previous_questions
            ):

                return response

            current_prompt = (
                f"{user_prompt}\n\n"

                "Your previous generated question "
                "was empty or had already been "
                "asked.\n"

                "Rejected Question:\n"
                f"{response.question}\n\n"

                "Generate a different clinically "
                "relevant question targeting "
                "unresolved evidence."
            )

        raise RuntimeError(
            "QuestionAgent failed to generate "
            "a new question after three attempts."
        )

    # ==============================================
    # 9. Normalize questions for duplicate checking
    # ==============================================

    @staticmethod
    def _normalize_question(
        question: str
    ) -> str:

        normalized = (
            question.strip().casefold()
        )

        normalized = normalized.rstrip(
            "?.!"
        ).strip()

        return " ".join(
            normalized.split()
        )
