
import math

from typing import Optional

from config import (
    INFORMATION_GAIN_WEIGHT,
    CONCENTRATION_WEIGHT
)

from schemas import (
    DiagnosisOutput,
    HypotheticalDiagnosisOutput,
    QuestionScore
)

from core.information_gain import (
    calculate_information_gain
)

from core.concentration import (
    calculate_concentration
)


# ==================================================
# 1. VALIDATE SCORING WEIGHTS
# ==================================================


def validate_scoring_weights(
    ig_weight: float,
    concentration_weight: float
) -> None:
    """
    Validate the weights used in the modified
    DEIG scoring formula.
    """

    weights = (
        ig_weight,
        concentration_weight
    )

    if any(
        not math.isfinite(weight)
        or weight < 0
        or weight > 1
        for weight in weights
    ):
        raise ValueError(
            "Scoring weights must be finite "
            "and between 0 and 1"
        )

    if not math.isclose(
        sum(weights),
        1.0,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):
        raise ValueError(
            "Scoring weights must sum to 1"
        )


# ==================================================
# 2. COMBINED QUESTION SCORE
# ==================================================


def calculate_combined_score(
    information_gain: float,
    concentration: float,
    strategy: str = "ig_gini",
    ig_weight: Optional[float] = None,
    concentration_weight: Optional[float] = None
) -> float:
    """
    Calculate the final candidate question score.

    Supported strategies:

    ig_only:
        Score = Information Gain

    ig_gini:
        Score = alpha * IG + gamma * Con
    """

    if strategy not in ("ig_only", "ig_gini"):

        raise ValueError(
            f"Unsupported scoring strategy: {strategy}"
        )

    if not math.isfinite(information_gain):

        raise ValueError(
            "Information Gain must be finite"
        )

    if (
        not math.isfinite(concentration)
        or concentration < 0
        or concentration > 1
    ):
        raise ValueError(
            "Concentration must be finite "
            "and between 0 and 1"
        )

    # Information Gain-only experiment.
    if strategy == "ig_only":

        return information_gain

    # Use configuration weights unless explicitly
    # overridden for an experiment.

    if ig_weight is None:

        ig_weight = INFORMATION_GAIN_WEIGHT

    if concentration_weight is None:

        concentration_weight = CONCENTRATION_WEIGHT

    validate_scoring_weights(
        ig_weight,
        concentration_weight
    )

    final_score = (
        ig_weight * information_gain
        + concentration_weight * concentration
    )

    return final_score


# ==================================================
# 3. MODIFIED DEIG ENGINE
# ==================================================


def calculate_deig(
    prior_predictions: DiagnosisOutput,
    hypothetical_predictions: HypotheticalDiagnosisOutput,
    strategy: str = "ig_gini",
    ig_weight: Optional[float] = None,
    concentration_weight: Optional[float] = None
) -> QuestionScore:
    """
    Evaluate one candidate question using:

    1. Shannon Entropy-based Information Gain
    2. Gini coefficient-based Concentration

    Semantic Divergence is excluded.
    """

    # --------------------------------------------------
    # Extract hypothetical diagnostic outputs
    # --------------------------------------------------

    yes_predictions = (
        hypothetical_predictions.yes_predictions
    )

    no_predictions = (
        hypothetical_predictions.no_predictions
    )

    # --------------------------------------------------
    # Calculate Information Gain
    # --------------------------------------------------

    ig_result = calculate_information_gain(
        prior_predictions=prior_predictions,
        yes_predictions=yes_predictions,
        no_predictions=no_predictions
    )

    # --------------------------------------------------
    # Calculate Concentration
    # --------------------------------------------------

    concentration_result = calculate_concentration(
        yes_predictions=yes_predictions,
        no_predictions=no_predictions
    )

    # --------------------------------------------------
    # Calculate final question score
    # --------------------------------------------------

    final_score = calculate_combined_score(
        information_gain=ig_result[
            "information_gain"
        ],
        concentration=concentration_result[
            "concentration"
        ],
        strategy=strategy,
        ig_weight=ig_weight,
        concentration_weight=concentration_weight
    )

    # --------------------------------------------------
    # Construct structured output
    # --------------------------------------------------

    return QuestionScore(

        question_id=(
            hypothetical_predictions.question_id
        ),

        prior_entropy=ig_result[
            "prior_entropy"
        ],

        yes_entropy=ig_result[
            "yes_entropy"
        ],

        no_entropy=ig_result[
            "no_entropy"
        ],

        expected_entropy=ig_result[
            "expected_entropy"
        ],

        information_gain=ig_result[
            "information_gain"
        ],

        gini_yes=concentration_result[
            "gini_yes"
        ],

        gini_no=concentration_result[
            "gini_no"
        ],

        concentration=concentration_result[
            "concentration"
        ],

        final_score=final_score
    )
