
# main.py

import argparse
import hashlib
import json
import math
import time
import traceback

from datetime import datetime
from pathlib import Path

from config import (
    BASE_DIR,
    DATA_PATH,
    MAX_TURNS,
    CONFIDENCE_THRESHOLD,
    EARLY_STOPPING,
    SPECIALIST_ACTIVATION_TURN,
    TOP_K_DIAGNOSES,
    SPECIALISTS,
    LLM_MODEL,

    QUESTIONING_STRATEGY,
    QUESTIONING_STRATEGIES,
    HYBRID_ACTIVATION_TURN,

    NUM_DISCRIMINATORY_QUESTIONS,
    NUM_EXISTING_QUESTIONS,
    NUM_CANDIDATE_QUESTIONS,

    HYPOTHETICAL_ANSWERS,
    NUM_HYPOTHETICAL_SIMULATIONS,

    INFORMATION_GAIN_WEIGHT,
    CONCENTRATION_WEIGHT,

    YES_OUTCOME_WEIGHT,
    NO_OUTCOME_WEIGHT
)

from core.llm_client import LLMClient
from core.orchestrator import Orchestrator

from utils.data_loader import DataLoader

from schemas import (
    ConsultationResult,
    QuestionSelectionOutput
)


# ==================================================
# 1. Parse command-line arguments
# ==================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "MeDxAgent: Multi-Agent Medical "
            "Diagnosis Research System"
        )
    )

    parser.add_argument(
        "--case-index",
        type=int,
        default=None,
        help="Zero-based index of a single patient."
    )

    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Starting patient index."
    )

    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="Ending patient index (exclusive)."
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all patient cases."
    )

    parser.add_argument(
        "--turns",
        type=int,
        default=MAX_TURNS,
        help="Maximum consultation turns."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="Confidence threshold for early stopping."
    )

    parser.add_argument(
        "--strategy",
        type=str,
        choices=QUESTIONING_STRATEGIES,
        default=QUESTIONING_STRATEGY,
        help=(
            "Questioning strategy: "
            "baseline, ig_only, or ig_gini."
        )
    )

    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Disable confidence-based termination."
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed consultation logs."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BASE_DIR / "results"),
        help="Directory for saving experiment results."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip successfully completed cases."
    )

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop execution after the first failed case."
    )

    args = parser.parse_args()

    # ----------------------------------------------
    # Validate experimental parameters
    # ----------------------------------------------

    if not 1 <= args.turns <= MAX_TURNS:

        parser.error(
            f"--turns must be between 1 and {MAX_TURNS}."
        )

    if (
        not math.isfinite(args.threshold)
        or not 0 <= args.threshold <= 100
    ):

        parser.error(
            "--threshold must be between 0 and 100."
        )

    # ----------------------------------------------
    # Prevent conflicting case selection arguments
    # ----------------------------------------------

    range_selected = (
        args.start is not None
        or args.end is not None
    )

    selection_modes = sum([
        args.case_index is not None,
        range_selected,
        args.all
    ])

    if selection_modes > 1:

        parser.error(
            "Use only one selection mode: "
            "--case-index, --start/--end, or --all."
        )

    if range_selected and (
        args.start is None
        or args.end is None
    ):

        parser.error(
            "--start and --end must be used together."
        )

    return args


# ==================================================
# 2. Select patient cases
# ==================================================

def select_cases(loader, args):

    total_cases = loader.get_total_cases()

    # Entire dataset

    if args.all:

        return loader.get_all_cases()

    # Selected range

    if args.start is not None:

        if not (
            0 <= args.start < args.end <= total_cases
        ):

            raise ValueError(
                f"Invalid patient range. Expected "
                f"0 <= start < end <= {total_cases}."
            )

        return loader.get_cases(
            args.start,
            args.end
        )

    # Single patient

    case_index = (
        args.case_index
        if args.case_index is not None
        else 0
    )

    if not 0 <= case_index < total_cases:

        raise ValueError(
            f"Case index must be between "
            f"0 and {total_cases - 1}."
        )

    return [
        loader.get_case(case_index)
    ]


# ==================================================
# 3. Generate experiment configuration
# ==================================================

def get_experiment_config(args):

    early_stopping = (
        EARLY_STOPPING
        and not args.no_early_stopping
    )

    strategy = args.strategy

    if strategy not in QUESTIONING_STRATEGIES:

        raise ValueError(
            f"Unsupported strategy: {strategy}"
        )

    hybrid_enabled = (
        strategy != "baseline"
    )

    # ----------------------------------------------
    # Determine effective scoring weights
    # ----------------------------------------------

    if strategy == "ig_only":

        ig_weight = 1.0

        concentration_weight = 0.0

    elif strategy == "ig_gini":

        ig_weight = INFORMATION_GAIN_WEIGHT

        concentration_weight = (
            CONCENTRATION_WEIGHT
        )

    else:

        ig_weight = None

        concentration_weight = None

    # ----------------------------------------------
    # Dataset fingerprint
    # ----------------------------------------------

    dataset_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    # ----------------------------------------------
    # Complete experiment configuration
    # ----------------------------------------------

    return {

        "model": LLM_MODEL,

        "max_turns": args.turns,

        "confidence_threshold":
            float(args.threshold),

        "early_stopping": early_stopping,

        "specialist_activation_turn":
            SPECIALIST_ACTIVATION_TURN,

        "top_k_diagnoses":
            TOP_K_DIAGNOSES,

        "specialists":
            list(SPECIALISTS),

        "knowledge_graph": False,

        "final_selector": False,

        "dataset_sha256": dataset_hash,

        # ------------------------------------------
        # Hybrid questioning configuration
        # ------------------------------------------

        "questioning_strategy": strategy,

        "hybrid_enabled": hybrid_enabled,

        "hybrid_activation_turn": (
            HYBRID_ACTIVATION_TURN
            if hybrid_enabled
            else None
        ),

        "num_candidate_questions": (
            NUM_CANDIDATE_QUESTIONS
            if hybrid_enabled
            else 0
        ),

        "num_discriminatory_questions": (
            NUM_DISCRIMINATORY_QUESTIONS
            if hybrid_enabled
            else 0
        ),

        "num_existing_questions": (
            NUM_EXISTING_QUESTIONS
            if hybrid_enabled
            else 0
        ),

        "hypothetical_answers": (
            list(HYPOTHETICAL_ANSWERS)
            if hybrid_enabled
            else []
        ),

        "num_hypothetical_simulations": (
            NUM_HYPOTHETICAL_SIMULATIONS
            if hybrid_enabled
            else 0
        ),

        "binary_candidate_questions":
            hybrid_enabled,

        "information_gain_weight":
            ig_weight,

        "concentration_weight":
            concentration_weight,

        "yes_outcome_weight": (
            YES_OUTCOME_WEIGHT
            if hybrid_enabled
            else None
        ),

        "no_outcome_weight": (
            NO_OUTCOME_WEIGHT
            if hybrid_enabled
            else None
        ),

        "semantic_divergence": False,

        "bayesian_updating": False,

        "hypothetical_diagnosis_mode": (
            "single_general_agent"
            if hybrid_enabled
            else None
        ),

        "tie_breaking_policy": (
            "Q3_then_Q1_then_Q2"
            if hybrid_enabled
            else None
        )

    }


# ==================================================
# 4. Create unique experiment identifier
# ==================================================

def get_experiment_id(experiment_config):

    config_string = json.dumps(
        experiment_config,
        sort_keys=True,
        allow_nan=False
    )

    config_hash = hashlib.sha256(
        config_string.encode("utf-8")
    ).hexdigest()[:12]

    return f"experiment_{config_hash}"


# ==================================================
# 5. Save JSON files safely
# ==================================================

def save_json(data, file_path):

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    try:

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        # Replace the final file only after
        # successful serialization.

        temporary_path.replace(file_path)

    finally:

        if temporary_path.exists():

            temporary_path.unlink()


# ==================================================
# 6. Load saved JSON result
# ==================================================

def load_json(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==================================================
# 7. Estimate nominal API requests
# ==================================================

def estimate_api_requests(
    turns,
    strategy="baseline"
):

    if not 1 <= turns <= MAX_TURNS:

        raise ValueError(
            f"Turns must be between 1 and {MAX_TURNS}"
        )

    if strategy not in QUESTIONING_STRATEGIES:

        raise ValueError(
            f"Unsupported strategy: {strategy}"
        )

    general_turns = min(
        turns,
        SPECIALIST_ACTIVATION_TURN - 1
    )

    specialist_turns = max(
        0,
        turns - SPECIALIST_ACTIVATION_TURN + 1
    )

    # First question: no API call.
    # Final evidence gap: skipped.
    # Judge Agent: one API call.

    general_requests = 5 * general_turns

    specialist_requests = (
        6 + len(SPECIALISTS)
    ) * specialist_turns

    baseline_requests = (
        general_requests
        + specialist_requests
        - 1
    )

    # ----------------------------------------------
    # Baseline strategy
    # ----------------------------------------------

    if strategy == "baseline":

        return baseline_requests

    # ----------------------------------------------
    # Hybrid strategy
    # ----------------------------------------------

    hybrid_turns = max(
        0,
        turns - HYBRID_ACTIVATION_TURN + 1
    )

    # One additional discriminatory generation call.
    # Six additional hypothetical simulation calls.
    #
    # The original Question Agent call is already
    # included in the baseline request estimate.

    additional_requests_per_turn = (
        1 + NUM_HYPOTHETICAL_SIMULATIONS
    )

    return (
        baseline_requests
        + hybrid_turns
        * additional_requests_per_turn
    )


# ==================================================
# 8. Display experiment configuration
# ==================================================

def display_experiment_info(
    experiment_id,
    experiment_config,
    selected_cases,
    total_cases,
    experiment_dir
):

    print("\n" + "=" * 70)

    print("MEDXAGENT — EXPERIMENT CONFIGURATION")

    print("=" * 70)

    print(f"Experiment ID: {experiment_id}")

    print(f"Model: {experiment_config['model']}")

    print(f"Dataset size: {total_cases}")

    print(f"Selected cases: {len(selected_cases)}")

    print(
        f"Maximum turns: "
        f"{experiment_config['max_turns']}"
    )

    print(
        f"Confidence threshold: "
        f"{experiment_config['confidence_threshold']}%"
    )

    print(
        f"Early stopping: "
        f"{experiment_config['early_stopping']}"
    )

    print(
        f"Specialist activation turn: "
        f"{SPECIALIST_ACTIVATION_TURN}"
    )

    print(
        f"Number of physicians: "
        f"{len(SPECIALISTS) + 1}"
    )

    print("Knowledge Graph: Disabled")

    print("Final Selector: Disabled")

    strategy = experiment_config[
        "questioning_strategy"
    ]

    print(
        f"\nQuestioning strategy: {strategy}"
    )

    if experiment_config["hybrid_enabled"]:

        print(
            f"Hybrid activation turn: "
            f"{experiment_config['hybrid_activation_turn']}"
        )

        print(
            f"Candidate questions per hybrid turn: "
            f"{experiment_config['num_candidate_questions']}"
        )

        print(
            f"Simulations per hybrid turn: "
            f"{experiment_config['num_hypothetical_simulations']}"
        )

        print(
            f"Information Gain weight: "
            f"{experiment_config['information_gain_weight']:.6f}"
        )

        print(
            f"Concentration weight: "
            f"{experiment_config['concentration_weight']:.6f}"
        )

        print(
            f"Yes outcome weight: "
            f"{experiment_config['yes_outcome_weight']}"
        )

        print(
            f"No outcome weight: "
            f"{experiment_config['no_outcome_weight']}"
        )

        print("Semantic Divergence: Disabled")

        print("Bayesian updating: Disabled")

    requests_per_case = estimate_api_requests(
        experiment_config["max_turns"],
        strategy
    )

    print(
        f"\nNominal requests per full-length case: "
        f"{requests_per_case}"
    )

    print(
        f"Nominal requests for selected cases: "
        f"{requests_per_case * len(selected_cases)}"
    )

    print(
        "Actual requests may differ due to "
        "early stopping and retries."
    )

    print(f"\nResults directory: {experiment_dir}")

    print("=" * 70)


# ==================================================
# 9. Validate saved question-selection history
# ==================================================

def validate_question_selection_history(
    case_record,
    experiment_config
):

    result = ConsultationResult.model_validate(
        case_record["result"]
    )

    history = case_record.get(
        "question_selection_history",
        []
    )

    if not isinstance(history, list):

        raise ValueError(
            "Question-selection history must be a list."
        )

    if len(result.conversation_history) != result.total_turns:

        raise ValueError(
            "Incomplete conversation history."
        )

    if not (
        1 <= result.total_turns
        <= experiment_config["max_turns"]
    ):

        raise ValueError(
            "Invalid consultation length."
        )

    conversation_turns = [
        turn.turn_number
        for turn in result.conversation_history
    ]

    if conversation_turns != list(
        range(1, result.total_turns + 1)
    ):

        raise ValueError(
            "Invalid conversation turn sequence."
        )

    strategy = experiment_config[
        "questioning_strategy"
    ]

    # ----------------------------------------------
    # Baseline must not contain hybrid records.
    # ----------------------------------------------

    if strategy == "baseline":

        if history:

            raise ValueError(
                "Baseline results cannot contain "
                "hybrid question selections."
            )

        return True

    # ----------------------------------------------
    # Validate expected hybrid selection turns.
    # ----------------------------------------------

    expected_turns = list(
        range(
            experiment_config[
                "hybrid_activation_turn"
            ],
            result.total_turns + 1
        )
    )

    if "question_selection_history" not in case_record:

        raise ValueError(
            "Missing question-selection history."
        )

    if len(history) != len(expected_turns):

        raise ValueError(
            "Incomplete question-selection history."
        )

    parsed_history = [

        QuestionSelectionOutput.model_validate(
            record
        )

        for record in history
    ]

    actual_turns = [

        record.turn_number

        for record in parsed_history
    ]

    if actual_turns != expected_turns:

        raise ValueError(
            "Invalid question-selection turn sequence."
        )

    # ----------------------------------------------
    # Validate prediction history.
    # ----------------------------------------------

    prediction_history = case_record[
        "prediction_history"
    ]

    if len(prediction_history) != result.total_turns:

        raise ValueError(
            "Incomplete prediction history."
        )

    prediction_turns = [

        record["turn"]

        for record in prediction_history
    ]

    if prediction_turns != list(
        range(1, result.total_turns + 1)
    ):

        raise ValueError(
            "Invalid prediction history sequence."
        )

    # ----------------------------------------------
    # Validate each selection record.
    # ----------------------------------------------

    for record in parsed_history:

        if record.strategy != strategy:

            raise ValueError(
                "Question-selection strategy mismatch."
            )

        selected = record.get_selected_question()

        actual_question = (
            result.conversation_history[
                record.turn_number - 1
            ].question
        )

        if (
            selected.candidate.question.strip()
            != actual_question.strip()
        ):

            raise ValueError(
                "Selected question does not match "
                "the actual conversation history."
            )

        # Question turn t must use predictions
        # generated at the end of turn t-1.

        previous_predictions = (
            prediction_history[
                record.turn_number - 2
            ]["predictions"]
        )

        if (
            record.prior_predictions.model_dump(
                mode="json"
            )
            != previous_predictions
        ):

            raise ValueError(
                "Selection prior predictions do not "
                "match previous-turn predictions."
            )

        # Verify that the saved final score uses
        # the strategy configured for this experiment.

        for evaluated in record.evaluated_questions:

            scores = evaluated.scores

            if not all(
                math.isfinite(value)

                for key, value
                in scores.model_dump().items()

                if key != "question_id"
            ):

                raise ValueError(
                    "Question scores must be finite."
                )

            expected_score = (
                experiment_config[
                    "information_gain_weight"
                ]
                * scores.information_gain

                + experiment_config[
                    "concentration_weight"
                ]
                * scores.concentration
            )

            if not math.isclose(
                scores.final_score,
                expected_score,
                rel_tol=1e-9,
                abs_tol=1e-9
            ):

                raise ValueError(
                    "Stored question score does not "
                    "match the experiment strategy."
                )

    return True


# ==================================================
# 10. Validate completed saved case
# ==================================================

def is_valid_saved_result(
    saved_result,
    case_id,
    experiment_config
):

    try:

        if saved_result.get("status") != "success":

            return False

        if (
            saved_result.get("experiment_config")
            != experiment_config
        ):

            return False

        if saved_result.get("case_id") != case_id:

            return False

        if (
            saved_result["result"]["case_id"]
            != case_id
        ):

            return False

        # Prevent Pydantic from silently converting
        # non-Boolean judgment values.

        if not isinstance(
            saved_result["result"]
            ["judgment"]["same"],
            bool
        ):

            return False

        validate_question_selection_history(
            saved_result,
            experiment_config
        )

        if not isinstance(
            saved_result["llm_usage"],
            dict
        ):

            return False

        return True

    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError
    ):

        return False


# ==================================================
# 11. Execute selected patient cases
# ==================================================

def run_experiment(
    args,
    selected_cases,
    experiment_config,
    experiment_dir
):

    experiment_dir = Path(experiment_dir)

    cases_dir = experiment_dir / "cases"

    errors_dir = experiment_dir / "errors"

    cases_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    errors_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # Store experiment configuration.
    # ----------------------------------------------

    config_path = (
        experiment_dir
        / "experiment_config.json"
    )

    if config_path.exists():

        existing_config = load_json(
            config_path
        )

        if existing_config != experiment_config:

            raise RuntimeError(
                "Experiment directory contains "
                "a different configuration."
            )

    save_json(
        experiment_config,
        config_path
    )

    # ----------------------------------------------
    # Initialize experiment counters.
    # ----------------------------------------------

    successful_cases = []

    failed_cases = []

    skipped_cases = 0

    interrupted = False

    processed_cases = 0

    total_cases = len(selected_cases)

    experiment_start_time = time.perf_counter()

    run_usage = {
        "total_requests": 0,
        "successful_requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0
    }

    # Lazy initialization:
    # No client is required if every selected
    # case has already been completed.

    llm = None

    orchestrator = None

    # ==============================================
    # Patient evaluation loop
    # ==============================================

    for index, patient_case in enumerate(
        selected_cases,
        start=1
    ):

        case_id = patient_case.case_id

        result_path = (
            cases_dir / f"{case_id}.json"
        )

        error_path = (
            errors_dir / f"{case_id}.json"
        )

        print("\n" + "#" * 70)

        print(
            f"PATIENT {index}/{total_cases}: "
            f"{case_id}",
            flush=True
        )

        print("#" * 70)

        # ------------------------------------------
        # 11.1 Resume completed cases.
        # ------------------------------------------

        if args.resume and result_path.exists():

            try:

                saved_result = load_json(
                    result_path
                )

                if is_valid_saved_result(
                    saved_result,
                    case_id,
                    experiment_config
                ):

                    successful_cases.append(
                        saved_result
                    )

                    skipped_cases += 1

                    processed_cases += 1

                    print(
                        "Already completed. Skipping."
                    )

                    continue

                print(
                    "Saved result failed validation. "
                    "Running case again."
                )

            except (
                OSError,
                ValueError,
                KeyError,
                TypeError
            ):

                print(
                    "Saved result is invalid. "
                    "Running case again."
                )

        case_start_time = time.perf_counter()

        usage_reset = False

        # ------------------------------------------
        # 11.2 Initialize agents and execute case.
        # ------------------------------------------

        try:

            if llm is None:

                llm = LLMClient()

            if orchestrator is None:

                orchestrator = Orchestrator(
                    llm_client=llm,

                    max_turns=(
                        experiment_config["max_turns"]
                    ),

                    confidence_threshold=(
                        experiment_config[
                            "confidence_threshold"
                        ]
                    ),

                    early_stopping=(
                        experiment_config[
                            "early_stopping"
                        ]
                    ),

                    verbose=not args.quiet,

                    questioning_strategy=(
                        experiment_config[
                            "questioning_strategy"
                        ]
                    )
                )

            # Reset state and usage before each case.

            orchestrator.last_state = None

            llm.reset_usage()

            usage_reset = True

            result = orchestrator.run(
                patient_case
            )

            elapsed_time = (
                time.perf_counter()
                - case_start_time
            )

            usage = llm.get_usage()

            state = orchestrator.last_state

            if state is None:

                raise RuntimeError(
                    "Consultation state is unavailable."
                )

            # --------------------------------------
            # Store final specialist predictions.
            # --------------------------------------

            ensemble_output = None

            if state.ensemble_output is not None:

                ensemble_output = (
                    state.ensemble_output.model_dump(
                        mode="json"
                    )
                )

            # --------------------------------------
            # Store hybrid question-selection history.
            # --------------------------------------

            question_selection_history = (
                state.get_question_selection_history_json()
            )

            # --------------------------------------
            # 11.3 Construct persistent result.
            # --------------------------------------

            case_record = {

                "status": "success",

                "case_id": case_id,

                "timestamp": datetime.now()
                    .astimezone()
                    .isoformat(),

                "experiment_config":
                    experiment_config,

                "ground_truth":
                    patient_case.ground_truth,

                "result":
                    result.model_dump(mode="json"),

                "prediction_history":
                    state.prediction_history,

                "final_specialist_predictions":
                    ensemble_output,

                "question_selection_history":
                    question_selection_history,

                "llm_usage": usage,

                "elapsed_seconds": elapsed_time

            }

            # Validate history before marking the
            # case as successfully completed.

            validate_question_selection_history(
                case_record,
                experiment_config
            )

            # Save immediately after consultation.

            save_json(
                case_record,
                result_path
            )

        # ------------------------------------------
        # 11.4 Handle manual interruption.
        # ------------------------------------------

        except KeyboardInterrupt:

            interrupted = True

            print(
                "\nExperiment interrupted by user."
            )

            print(
                "Previously completed cases "
                "have been saved."
            )

            break

        # ------------------------------------------
        # 11.5 Handle consultation failures.
        # ------------------------------------------

        except Exception as error:

            elapsed_time = (
                time.perf_counter()
                - case_start_time
            )

            state = (
                orchestrator.last_state
                if orchestrator is not None
                and usage_reset
                else None
            )

            usage = (
                llm.get_usage()
                if llm is not None
                and usage_reset
                else {
                    key: 0
                    for key in run_usage
                }
            )

            error_record = {

                "status": "failed",

                "case_id": case_id,

                "timestamp": datetime.now()
                    .astimezone()
                    .isoformat(),

                "experiment_config":
                    experiment_config,

                "error_type":
                    type(error).__name__,

                "error_message":
                    str(error),

                "traceback":
                    traceback.format_exc(),

                "current_turn": (
                    state.current_turn
                    if state is not None
                    else 0
                ),

                "completed_conversation_turns": (
                    len(state.conversation_history)
                    if state is not None
                    else 0
                ),

                "completed_prediction_turns": (
                    len(state.prediction_history)
                    if state is not None
                    else 0
                ),

                "question_selection_history": (
                    state.get_question_selection_history_json()
                    if state is not None
                    else []
                ),

                "llm_usage": usage,

                "elapsed_seconds": elapsed_time

            }

            save_json(
                error_record,
                error_path
            )

            failed_cases.append(
                error_record
            )

            processed_cases += 1

            print(f"\nCASE FAILED: {case_id}")

            print(f"Error: {error}")

            print(f"Error record: {error_path}")

            if args.fail_fast:

                print(
                    "Fail-fast enabled. "
                    "Stopping experiment."
                )

                break

        # ------------------------------------------
        # 11.6 Successful case.
        # ------------------------------------------

        else:

            successful_cases.append(
                case_record
            )

            processed_cases += 1

            # Remove old error record.
            # Cleanup failures must not mark an
            # already saved consultation as failed.

            if error_path.exists():

                try:

                    error_path.unlink()

                except OSError as cleanup_error:

                    print(
                        "Warning: Could not remove "
                        f"old error record: {cleanup_error}"
                    )

            print("\n" + "-" * 70)

            print(f"Case ID: {case_id}")

            print(
                f"Questioning strategy: "
                f"{experiment_config['questioning_strategy']}"
            )

            print(
                f"Final diagnosis: "
                f"{result.final_diagnosis.disease}"
            )

            print(
                f"Confidence: "
                f"{result.final_diagnosis.conf}%"
            )

            print(
                f"Ground truth: "
                f"{patient_case.ground_truth}"
            )

            print(
                f"Correct diagnosis: "
                f"{result.judgment.same}"
            )

            print(
                f"Total turns: "
                f"{result.total_turns}"
            )

            print(
                f"Termination reason: "
                f"{result.termination_reason}"
            )

            print(
                f"Hybrid selection records: "
                f"{len(question_selection_history)}"
            )

            print(
                f"API requests: "
                f"{usage['total_requests']}"
            )

            print(
                f"Total tokens: "
                f"{usage['total_tokens']}"
            )

            print(
                f"Elapsed time: "
                f"{elapsed_time:.2f} seconds"
            )

            print(f"Result saved: {result_path}")

            print("-" * 70)

        # ------------------------------------------
        # 11.7 Accumulate current-run API usage.
        # ------------------------------------------

        finally:

            if llm is not None and usage_reset:

                usage = llm.get_usage()

                for key in run_usage:

                    run_usage[key] += usage.get(
                        key,
                        0
                    )

    # ==============================================
    # 12. Generate experiment summary.
    # ==============================================

    elapsed_time = (
        time.perf_counter()
        - experiment_start_time
    )

    summary = generate_summary(
        successful_cases=successful_cases,
        failed_cases=failed_cases,
        skipped_cases=skipped_cases,
        processed_cases=processed_cases,
        total_cases=total_cases,
        elapsed_time=elapsed_time,
        run_usage=run_usage,
        interrupted=interrupted
    )

    summary["experiment_config"] = (
        experiment_config
    )

    save_json(
        summary,
        experiment_dir / "summary.json"
    )

    display_summary(
        summary,
        experiment_dir
    )

    return summary


# ==================================================
# 13. Generate hybrid question-selection summary
# ==================================================

def generate_question_selection_summary(
    successful_cases
):

    selection_counts = {
        "Q1": 0,
        "Q2": 0,
        "Q3": 0
    }

    total_selection_turns = 0

    total_candidates = 0

    total_simulations = 0

    total_information_gain = 0.0

    total_concentration = 0.0

    total_final_score = 0.0

    selected_information_gain = 0.0

    selected_concentration = 0.0

    selected_final_score = 0.0

    negative_ig_candidates = 0

    negative_ig_selections = 0

    hybrid_cases = 0

    for case_record in successful_cases:

        history = case_record.get(
            "question_selection_history",
            []
        )

        if history:

            hybrid_cases += 1

        for selection in history:

            total_selection_turns += 1

            selected_id = selection[
                "selected_question_id"
            ]

            selection_counts[
                selected_id
            ] += 1

            evaluated_questions = selection[
                "evaluated_questions"
            ]

            total_candidates += len(
                evaluated_questions
            )

            for evaluated in evaluated_questions:

                candidate = evaluated["candidate"]

                scores = evaluated["scores"]

                # Every evaluated question has
                # one Yes and one No simulation.

                total_simulations += 2

                ig = scores["information_gain"]

                concentration = scores[
                    "concentration"
                ]

                final_score = scores[
                    "final_score"
                ]

                total_information_gain += ig

                total_concentration += concentration

                total_final_score += final_score

                if ig < 0:

                    negative_ig_candidates += 1

                if candidate["question_id"] == selected_id:

                    selected_information_gain += ig

                    selected_concentration += concentration

                    selected_final_score += final_score

                    if ig < 0:

                        negative_ig_selections += 1

    # ----------------------------------------------
    # Calculate selection frequencies.
    # ----------------------------------------------

    selection_percentages = {

        question_id: (
            count / total_selection_turns * 100
            if total_selection_turns > 0
            else None
        )

        for question_id, count
        in selection_counts.items()

    }

    def average(total, count):

        return (
            total / count
            if count > 0
            else None
        )

    rejected_candidates = (
        total_candidates - total_selection_turns
    )

    return {

        "cases_with_hybrid_selection":
            hybrid_cases,

        "total_selection_turns":
            total_selection_turns,

        "total_candidate_questions":
            total_candidates,

        "total_hypothetical_simulations":
            total_simulations,

        "selection_counts":
            selection_counts,

        "selection_percentages":
            selection_percentages,

        "average_candidate_information_gain":
            average(
                total_information_gain,
                total_candidates
            ),

        "average_candidate_concentration":
            average(
                total_concentration,
                total_candidates
            ),

        "average_candidate_score":
            average(
                total_final_score,
                total_candidates
            ),

        "average_selected_information_gain":
            average(
                selected_information_gain,
                total_selection_turns
            ),

        "average_selected_concentration":
            average(
                selected_concentration,
                total_selection_turns
            ),

        "average_selected_score":
            average(
                selected_final_score,
                total_selection_turns
            ),

        "average_rejected_information_gain":
            average(
                total_information_gain
                - selected_information_gain,
                rejected_candidates
            ),

        "average_rejected_concentration":
            average(
                total_concentration
                - selected_concentration,
                rejected_candidates
            ),

        "average_rejected_score":
            average(
                total_final_score
                - selected_final_score,
                rejected_candidates
            ),

        "negative_ig_candidates":
            negative_ig_candidates,

        "negative_ig_selections":
            negative_ig_selections,

        "negative_ig_candidate_percentage": (
            negative_ig_candidates
            / total_candidates * 100
            if total_candidates > 0
            else None
        ),

        "negative_ig_selection_percentage": (
            negative_ig_selections
            / total_selection_turns * 100
            if total_selection_turns > 0
            else None
        )

    }


# ==================================================
# 14. Calculate experiment summary
# ==================================================

def generate_summary(
    successful_cases,
    failed_cases,
    skipped_cases,
    processed_cases,
    total_cases,
    elapsed_time,
    run_usage,
    interrupted
):

    completed = len(successful_cases)

    failed = len(failed_cases)

    correct = sum(
        int(record["result"]["judgment"]["same"])
        for record in successful_cases
    )

    incorrect = completed - correct

    accuracy = (
        correct / completed * 100
        if completed > 0
        else None
    )

    completion_rate = (
        completed / total_cases * 100
        if total_cases > 0
        else 0
    )

    total_turns = sum(
        record["result"]["total_turns"]
        for record in successful_cases
    )

    average_turns = (
        total_turns / completed
        if completed > 0
        else None
    )

    average_confidence = (
        sum(
            record["result"]["final_diagnosis"]["conf"]
            for record in successful_cases
        ) / completed
        if completed > 0
        else None
    )

    confidence_terminations = sum(
        record["result"]["termination_reason"]
        == "confidence_threshold_reached"
        for record in successful_cases
    )

    max_turn_terminations = sum(
        record["result"]["termination_reason"]
        == "max_turns_reached"
        for record in successful_cases
    )

    # Usage for all successful selected cases,
    # including previously saved cases.

    successful_case_usage = {}

    for key in run_usage:

        successful_case_usage[key] = sum(
            record["llm_usage"].get(key, 0)
            for record in successful_cases
        )

    # Hybrid questioning statistics.

    question_selection_summary = (
        generate_question_selection_summary(
            successful_cases
        )
    )

    return {

        "selected_cases": total_cases,

        "processed_cases": processed_cases,

        "completed_cases": completed,

        "newly_completed_cases":
            completed - skipped_cases,

        "failed_cases": failed,

        "skipped_cases": skipped_cases,

        "unprocessed_cases":
            total_cases - processed_cases,

        "correct_diagnoses": correct,

        "incorrect_diagnoses": incorrect,

        "accuracy_percent": accuracy,

        "completion_rate_percent":
            completion_rate,

        "total_consultation_turns": total_turns,

        "average_turns": average_turns,

        "average_final_confidence":
            average_confidence,

        "confidence_based_terminations":
            confidence_terminations,

        "max_turn_terminations":
            max_turn_terminations,

        "successful_case_usage":
            successful_case_usage,

        "current_run_usage":
            run_usage,

        "current_run_elapsed_seconds":
            elapsed_time,

        "current_run_elapsed_minutes":
            elapsed_time / 60,

        "interrupted": interrupted,

        "failed_case_ids": [
            record["case_id"]
            for record in failed_cases
        ],

        "question_selection_summary":
            question_selection_summary

    }


# ==================================================
# 15. Display final experiment summary
# ==================================================

def display_summary(summary, experiment_dir):

    print("\n" + "=" * 70)

    print("MEDXAGENT — FINAL EXPERIMENT SUMMARY")

    print("=" * 70)

    config = summary.get(
        "experiment_config",
        {}
    )

    print(
        f"Questioning strategy: "
        f"{config.get('questioning_strategy', 'baseline')}"
    )

    print(
        f"Selected cases: "
        f"{summary['selected_cases']}"
    )

    print(
        f"Completed cases: "
        f"{summary['completed_cases']}"
    )

    print(
        f"Newly completed: "
        f"{summary['newly_completed_cases']}"
    )

    print(
        f"Failed cases: "
        f"{summary['failed_cases']}"
    )

    print(
        f"Skipped previously completed cases: "
        f"{summary['skipped_cases']}"
    )

    print(
        f"Unprocessed cases: "
        f"{summary['unprocessed_cases']}"
    )

    print(
        f"\nCorrect diagnoses: "
        f"{summary['correct_diagnoses']}"
    )

    print(
        f"Incorrect diagnoses: "
        f"{summary['incorrect_diagnoses']}"
    )

    accuracy = summary["accuracy_percent"]

    if accuracy is not None:

        print(
            f"Diagnostic accuracy "
            f"(completed cases): {accuracy:.2f}%"
        )

    else:

        print(
            "Diagnostic accuracy: N/A "
            "(no completed consultations)"
        )

    print(
        f"Completion rate: "
        f"{summary['completion_rate_percent']:.2f}%"
    )

    if summary["average_turns"] is not None:

        print(
            f"\nAverage consultation turns: "
            f"{summary['average_turns']:.2f}"
        )

        print(
            f"Average final confidence: "
            f"{summary['average_final_confidence']:.2f}%"
        )

    print(
        f"Confidence-based terminations: "
        f"{summary['confidence_based_terminations']}"
    )

    print(
        f"Maximum-turn terminations: "
        f"{summary['max_turn_terminations']}"
    )

    # ----------------------------------------------
    # Display hybrid question-selection statistics.
    # ----------------------------------------------

    hybrid_summary = summary[
        "question_selection_summary"
    ]

    if config.get("hybrid_enabled", False):

        print("\nHYBRID QUESTION-SELECTION SUMMARY")

        print(
            f"Cases with hybrid selection: "
            f"{hybrid_summary['cases_with_hybrid_selection']}"
        )

        print(
            f"Total selection turns: "
            f"{hybrid_summary['total_selection_turns']}"
        )

        print(
            f"Candidate questions evaluated: "
            f"{hybrid_summary['total_candidate_questions']}"
        )

        print(
            f"Hypothetical simulations: "
            f"{hybrid_summary['total_hypothetical_simulations']}"
        )

        for question_id in ["Q1", "Q2", "Q3"]:

            count = hybrid_summary[
                "selection_counts"
            ][question_id]

            percentage = hybrid_summary[
                "selection_percentages"
            ][question_id]

            if percentage is None:

                print(
                    f"{question_id} selected: "
                    f"{count}"
                )

            else:

                print(
                    f"{question_id} selected: "
                    f"{count} ({percentage:.2f}%)"
                )

        if hybrid_summary[
            "total_selection_turns"
        ] > 0:

            print(
                f"\nAverage selected Information Gain: "
                f"{hybrid_summary['average_selected_information_gain']:.6f}"
            )

            print(
                f"Average selected Concentration: "
                f"{hybrid_summary['average_selected_concentration']:.6f}"
            )

            print(
                f"Average selected score: "
                f"{hybrid_summary['average_selected_score']:.6f}"
            )

            print(
                f"Average rejected score: "
                f"{hybrid_summary['average_rejected_score']:.6f}"
            )

            print(
                f"Negative IG candidates: "
                f"{hybrid_summary['negative_ig_candidates']}"
            )

            print(
                f"Negative IG selections: "
                f"{hybrid_summary['negative_ig_selections']}"
            )

    # ----------------------------------------------
    # Display API usage.
    # ----------------------------------------------

    print("\nCURRENT RUN LLM USAGE")

    for key, value in (
        summary["current_run_usage"].items()
    ):

        print(f"{key}: {value}")

    print(
        f"\nCurrent run elapsed time: "
        f"{summary['current_run_elapsed_seconds']:.2f} "
        f"seconds"
    )

    print(
        f"Current run elapsed minutes: "
        f"{summary['current_run_elapsed_minutes']:.2f}"
    )

    print(f"\nResults directory: {experiment_dir}")

    print(
        f"Summary saved: "
        f"{experiment_dir / 'summary.json'}"
    )

    print("=" * 70)


# ==================================================
# 16. Main entry point
# ==================================================

def main():

    args = parse_arguments()

    # Load dataset.

    loader = DataLoader()

    selected_cases = select_cases(
        loader,
        args
    )

    if not selected_cases:

        raise RuntimeError(
            "No patient cases selected."
        )

    # Generate experiment configuration.

    experiment_config = get_experiment_config(
        args
    )

    experiment_id = get_experiment_id(
        experiment_config
    )

    # Initialize experiment directory.

    experiment_dir = (
        Path(args.output_dir)
        / experiment_id
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    display_experiment_info(
        experiment_id=experiment_id,
        experiment_config=experiment_config,
        selected_cases=selected_cases,
        total_cases=loader.get_total_cases(),
        experiment_dir=experiment_dir
    )

    # Run experiment.

    summary = run_experiment(
        args=args,
        selected_cases=selected_cases,
        experiment_config=experiment_config,
        experiment_dir=experiment_dir
    )

    if summary["interrupted"]:

        raise SystemExit(130)

    if summary["failed_cases"] > 0:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
