
# schemas.py

from pydantic import BaseModel, Field
from typing import List, Optional

from config import TOP_K_DIAGNOSES

from typing import List, Optional, Literal

from pydantic import BaseModel, Field, model_validator


# ==================================================
# 1. Patient Case
# ==================================================

class PatientCase(BaseModel):

    case_id: str

    case_information: str

    physical_examination: str

    diagnostic_tests: str

    ground_truth: List[str]

    @property
    def case_description(self) -> str:
        return (
            f"Case Information:\n"
            f"{self.case_information}\n\n"
            f"Physical Examination:\n"
            f"{self.physical_examination}\n\n"
            f"Diagnostic Tests:\n"
            f"{self.diagnostic_tests}"
        )


# ==================================================
# 2. Question Agent Output
# ==================================================

class Question(BaseModel):
    question: str = Field(min_length=1)


# ==================================================
# 3. Patient Agent Output
# ==================================================

class PatientResponse(BaseModel):
    answer: str = Field(min_length=1)


# ==================================================
# 4. Conversation Turn
# ==================================================

class ConversationTurn(BaseModel):
    turn_number: int = Field(ge=1)
    question: str
    answer: str


# ==================================================
# 5. Summarizer Agent Output
# ==================================================

class ClinicalSummary(BaseModel):
    summary: str = Field(min_length=1)


# ==================================================
# 6. Individual Diagnosis
# ==================================================

class Diagnosis(BaseModel):
    disease: str = Field(min_length=1)
    conf: float = Field(ge=0, le=100)
    reason: str = Field(min_length=1)


# ==================================================
# 7. Diagnosis Agent Output
# ==================================================

class DiagnosisOutput(BaseModel):
    predictions: List[Diagnosis] = Field(
        min_length=TOP_K_DIAGNOSES,
        max_length=TOP_K_DIAGNOSES
    )


# ==================================================
# 8. Diagnosis-Specific Evidence Gap
# ==================================================

class EvidenceGap(BaseModel):
    disease: str
    missing_evidence: str


# ==================================================
# 9. Evidence Gap Agent Output
# ==================================================

class EvidenceGapOutput(BaseModel):
    general_gaps: List[str] = Field(
        default_factory=list,
        max_length=3
    )

    diagnosis_specific_gaps: List[EvidenceGap] = Field(
        default_factory=list,
        max_length=3
    )


# ==================================================
# 10. Individual Specialist Output
# ==================================================

class SpecialistOutput(BaseModel):
    specialty: str
    predictions: List[Diagnosis] = Field(
        min_length=TOP_K_DIAGNOSES,
        max_length=TOP_K_DIAGNOSES
    )


# ==================================================
# 11. Specialist Ensemble Output
# ==================================================

class SpecialistEnsembleOutput(BaseModel):
    specialist_predictions: List[SpecialistOutput]


# ==================================================
# 12. Judge Agent Output
# ==================================================

class JudgeOutput(BaseModel):
    same: bool
    explanation: str


# ==================================================
# 13. Final Consultation Result
# ==================================================

class ConsultationResult(BaseModel):
    case_id: str
    total_turns: int
    conversation_history: List[ConversationTurn]
    clinical_summary: ClinicalSummary
    final_predictions: DiagnosisOutput
    final_diagnosis: Diagnosis
    termination_reason: str
    judgment: JudgeOutput



# ==================================================
# HYBRID QUESTIONING SCHEMAS
# ==================================================


class CandidateQuestion(BaseModel):
    """
    Represents one candidate question.
    """

    question_id: Literal["Q1", "Q2", "Q3"]

    question: str = Field(min_length=1)

    source: Literal[
        "discriminatory",
        "existing"
    ]

    leading_disease: Optional[str] = None

    alternative_disease: Optional[str] = None

    @model_validator(mode="after")
    def validate_candidate(self):

        if not self.question.strip():
            raise ValueError("Question cannot be empty")

        if self.question_id in ("Q1", "Q2"):

            if self.source != "discriminatory":
                raise ValueError(
                    "Q1 and Q2 must be discriminatory"
                )

            if not self.leading_disease or not self.alternative_disease:
                raise ValueError(
                    "Discriminatory questions require two diseases"
                )

            if (
                self.leading_disease.strip().casefold()
                == self.alternative_disease.strip().casefold()
            ):
                raise ValueError(
                    "Compared diseases must be different"
                )

        else:

            if self.source != "existing":
                raise ValueError(
                    "Q3 must use the existing question approach"
                )

            if (
                self.leading_disease is not None
                or self.alternative_disease is not None
            ):
                raise ValueError(
                    "Q3 must not specify a disease pair"
                )

        return self


# ==================================================
# DISCRIMINATORY QUESTION OUTPUT
# ==================================================


class DiscriminatoryQuestionOutput(BaseModel):
    """
    Two questions generated using D1 vs D2
    and D1 vs D3.
    """

    questions: List[CandidateQuestion] = Field(
        min_length=2,
        max_length=2
    )

    @model_validator(mode="after")
    def validate_questions(self):

        ids = {
            question.question_id
            for question in self.questions
        }

        if ids != {"Q1", "Q2"}:
            raise ValueError(
                "Discriminatory output must contain Q1 and Q2"
            )

        return self


# ==================================================
# CANDIDATE QUESTION OUTPUT
# ==================================================


class CandidateQuestionOutput(BaseModel):
    """
    All three candidate questions.
    """

    questions: List[CandidateQuestion] = Field(
        min_length=3,
        max_length=3
    )

    @model_validator(mode="after")
    def validate_questions(self):

        ids = {
            question.question_id
            for question in self.questions
        }

        if ids != {"Q1", "Q2", "Q3"}:
            raise ValueError(
                "Candidate output must contain Q1, Q2 and Q3"
            )

        normalized_questions = [
            " ".join(
                question.question.strip()
                .casefold().rstrip("?").split()
            )
            for question in self.questions
        ]

        if len(set(normalized_questions)) != 3:
            raise ValueError(
                "Candidate questions must be unique"
            )

        return self


# ==================================================
# HYPOTHETICAL DIAGNOSIS OUTPUT
# ==================================================


class HypotheticalDiagnosisOutput(BaseModel):
    """
    Diagnostic predictions for both hypothetical
    answers to a candidate question.
    """

    question_id: Literal["Q1", "Q2", "Q3"]

    yes_predictions: DiagnosisOutput

    no_predictions: DiagnosisOutput


# ==================================================
# QUESTION SCORE
# ==================================================


class QuestionScore(BaseModel):
    """
    Mathematical scores calculated for one question.
    """

    question_id: Literal["Q1", "Q2", "Q3"]

    prior_entropy: float = Field(ge=0)

    yes_entropy: float = Field(ge=0)

    no_entropy: float = Field(ge=0)

    expected_entropy: float = Field(ge=0)

    information_gain: float

    gini_yes: float = Field(ge=0, le=1)

    gini_no: float = Field(ge=0, le=1)

    concentration: float = Field(ge=0, le=1)

    final_score: float


# ==================================================
# EVALUATED QUESTION
# ==================================================


class EvaluatedQuestion(BaseModel):
    """
    Stores the candidate question, its hypothetical
    predictions and its mathematical scores.
    """

    candidate: CandidateQuestion

    hypothetical_predictions: HypotheticalDiagnosisOutput

    scores: QuestionScore

    @model_validator(mode="after")
    def validate_question_ids(self):

        if not (
            self.candidate.question_id
            == self.hypothetical_predictions.question_id
            == self.scores.question_id
        ):
            raise ValueError(
                "Question IDs must match across all outputs"
            )

        return self


# ==================================================
# QUESTION SELECTION OUTPUT
# ==================================================


class QuestionSelectionOutput(BaseModel):
    """
    Complete question-selection record for one turn.
    """

    turn_number: int = Field(ge=2)

    strategy: Literal["ig_only", "ig_gini"]

    prior_predictions: DiagnosisOutput

    evaluated_questions: List[EvaluatedQuestion] = Field(
        min_length=3,
        max_length=3
    )

    selected_question_id: Literal["Q1", "Q2", "Q3"]

    @model_validator(mode="after")
    def validate_selection(self):

        ids = {
            item.candidate.question_id
            for item in self.evaluated_questions
        }

        if ids != {"Q1", "Q2", "Q3"}:
            raise ValueError(
                "Selection must contain Q1, Q2 and Q3"
            )

        selected = self.get_selected_question()

        best_score = max(
            item.scores.final_score
            for item in self.evaluated_questions
        )

        if selected.scores.final_score < best_score - 1e-9:
            raise ValueError(
                "Selected question must have the highest score"
            )

        return self

    def get_selected_question(self) -> EvaluatedQuestion:

        for item in self.evaluated_questions:

            if item.candidate.question_id == self.selected_question_id:

                return item

        raise ValueError("Selected question not found")

