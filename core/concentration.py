
import math

from typing import List, Dict

from schemas import DiagnosisOutput

from config import (
    YES_OUTCOME_WEIGHT,
    NO_OUTCOME_WEIGHT
)

from core.information_gain import (
    extract_confidence_scores
)


# ==================================================
# 1. GINI COEFFICIENT
# ==================================================


def calculate_gini(
    confidence_scores: List[float]
) -> float:
    """
    Calculate the Gini coefficient of a set
    of diagnostic confidence scores.

    A Gini coefficient of zero represents
    equal confidence across all diagnoses.

    Higher values represent greater inequality.

    Normalization is not required.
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

    # Gini requires ascending order.
    scores = sorted(confidence_scores)

    n = len(scores)

    numerator = sum(
        (2 * k - (n + 1)) * score
        for k, score in enumerate(
            scores,
            start=1
        )
    )

    denominator = n * total

    gini = numerator / denominator

    return max(0.0, min(1.0, gini))


# ==================================================
# 2. DIAGNOSTIC GINI COEFFICIENT
# ==================================================


def calculate_diagnostic_gini(
    diagnosis_output: DiagnosisOutput
) -> float:
    """
    Calculate the Gini coefficient directly
    from a DiagnosisOutput object.
    """

    confidence_scores = extract_confidence_scores(
        diagnosis_output
    )

    return calculate_gini(
        confidence_scores
    )


# ==================================================
# 3. CONCENTRATION SCORE
# ==================================================


def calculate_concentration(
    yes_predictions: DiagnosisOutput,
    no_predictions: DiagnosisOutput
) -> Dict[str, float]:
    """
    Calculate Concentration for a candidate
    question using hypothetical Yes and No
    diagnostic predictions.

    Con = 0.5 * (1 - Gini_yes)
        + 0.5 * (1 - Gini_no)

    A higher Concentration score rewards
    more evenly distributed confidence.
    """

    gini_yes = calculate_diagnostic_gini(
        yes_predictions
    )

    gini_no = calculate_diagnostic_gini(
        no_predictions
    )

    weights = (
        YES_OUTCOME_WEIGHT,
        NO_OUTCOME_WEIGHT
    )

    if any(
        not math.isfinite(weight)
        or weight < 0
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

    concentration = (
        YES_OUTCOME_WEIGHT * (1 - gini_yes)
        + NO_OUTCOME_WEIGHT * (1 - gini_no)
    )

    return {
        "gini_yes": gini_yes,
        "gini_no": gini_no,
        "concentration": concentration
    }
