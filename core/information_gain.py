
import math

from typing import List, Dict

from config import (
    YES_OUTCOME_WEIGHT,
    NO_OUTCOME_WEIGHT
)

from schemas import DiagnosisOutput


# ==================================================
# 1. NORMALIZE CONFIDENCE SCORES
# ==================================================


def normalize_confidence_scores(
    confidence_scores: List[float]
) -> List[float]:
    """
    Convert independent confidence scores into
    a normalized probability distribution.

    Example:
        [90, 80, 70]

    Returns:
        [0.375, 0.3333, 0.2917]
    """

    if not confidence_scores:
        raise ValueError(
            "Confidence scores cannot be empty"
        )

    if any(
        not math.isfinite(score)
        or score < 0
        or score > 100
        for score in confidence_scores
    ):
        raise ValueError(
            "Confidence scores must be finite "
            "and between 0 and 100"
        )

    total = sum(confidence_scores)

    if total <= 0:
        raise ValueError(
            "Total confidence must be greater than zero"
        )

    return [
        score / total
        for score in confidence_scores
    ]


# ==================================================
# 2. SHANNON ENTROPY
# ==================================================


def calculate_entropy(
    probabilities: List[float]
) -> float:
    """
    Calculate Shannon Entropy using base-2 logarithm.

    H(P) = -sum(p * log2(p))

    Entropy is measured in bits.
    """

    if not probabilities:
        raise ValueError(
            "Probability distribution cannot be empty"
        )

    if any(
        not math.isfinite(p)
        or p < 0
        or p > 1
        for p in probabilities
    ):
        raise ValueError(
            "Probabilities must be finite "
            "and between 0 and 1"
        )

    if not math.isclose(
        sum(probabilities),
        1.0,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):
        raise ValueError(
            "Probabilities must sum to 1"
        )

    entropy = -sum(
        p * math.log2(p)
        for p in probabilities
        if p > 0
    )

    return max(0.0, entropy)


# ==================================================
# 3. EXTRACT DIAGNOSTIC CONFIDENCE SCORES
# ==================================================


def extract_confidence_scores(
    diagnosis_output: DiagnosisOutput
) -> List[float]:
    """
    Extract confidence scores from DiagnosisOutput.
    """

    return [
        diagnosis.conf
        for diagnosis in diagnosis_output.predictions
    ]


# ==================================================
# 4. DIAGNOSTIC ENTROPY
# ==================================================


def calculate_diagnostic_entropy(
    diagnosis_output: DiagnosisOutput
) -> float:
    """
    Calculate entropy directly from a diagnostic output.
    """

    confidence_scores = extract_confidence_scores(
        diagnosis_output
    )

    probabilities = normalize_confidence_scores(
        confidence_scores
    )

    return calculate_entropy(probabilities)


# ==================================================
# 5. EXPECTED ENTROPY
# ==================================================


def calculate_expected_entropy(
    yes_entropy: float,
    no_entropy: float
) -> float:
    """
    Calculate expected entropy assuming equal
    probabilities of hypothetical Yes and No answers.
    """

    if any(
        not math.isfinite(value) or value < 0
        for value in (yes_entropy, no_entropy)
    ):
        raise ValueError(
            "Entropy values must be finite "
            "and non-negative"
        )

    weights = (
        YES_OUTCOME_WEIGHT,
        NO_OUTCOME_WEIGHT
    )

    if any(
        not math.isfinite(weight) or weight < 0
        for weight in weights
    ) or not math.isclose(
        sum(weights),
        1.0,
        abs_tol=1e-9
    ):
        raise ValueError(
            "Outcome weights must be non-negative "
            "and sum to 1"
        )

    expected_entropy = (
        YES_OUTCOME_WEIGHT * yes_entropy
        + NO_OUTCOME_WEIGHT * no_entropy
    )

    return expected_entropy


# ==================================================
# 6. INFORMATION GAIN
# ==================================================


def calculate_information_gain(
    prior_predictions: DiagnosisOutput,
    yes_predictions: DiagnosisOutput,
    no_predictions: DiagnosisOutput
) -> Dict[str, float]:
    """
    Calculate Information Gain for one candidate
    question using hypothetical Yes and No predictions.

    IG = H(prior) - Expected Entropy

    Negative Information Gain is preserved.
    """

    prior_entropy = calculate_diagnostic_entropy(
        prior_predictions
    )

    yes_entropy = calculate_diagnostic_entropy(
        yes_predictions
    )

    no_entropy = calculate_diagnostic_entropy(
        no_predictions
    )

    expected_entropy = calculate_expected_entropy(
        yes_entropy,
        no_entropy
    )

    information_gain = (
        prior_entropy - expected_entropy
    )

    return {
        "prior_entropy": prior_entropy,
        "yes_entropy": yes_entropy,
        "no_entropy": no_entropy,
        "expected_entropy": expected_entropy,
        "information_gain": information_gain
    }
