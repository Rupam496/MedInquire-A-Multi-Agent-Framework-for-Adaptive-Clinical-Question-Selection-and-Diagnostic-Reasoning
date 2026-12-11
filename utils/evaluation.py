
# utils/evaluation.py

import argparse
import csv
import json
import math

from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Optional

from config import BASE_DIR

from schemas import (
    ConsultationResult,
    QuestionSelectionOutput
)


class Evaluator:

    # ==============================================
    # 1. Initialize evaluator
    # ==============================================

    def __init__(self, experiment_dir):

        self.experiment_dir = Path(experiment_dir)

        self.cases_dir = (
            self.experiment_dir / "cases"
        )

        self.errors_dir = (
            self.experiment_dir / "errors"
        )

        self.evaluation_dir = (
            self.experiment_dir / "evaluation"
        )

        if not self.experiment_dir.is_dir():

            raise FileNotFoundError(
                f"Experiment directory not found: "
                f"{self.experiment_dir}"
            )

        self.experiment_config = self._load_json(
            self.experiment_dir
            / "experiment_config.json"
        )

        # Older baseline experiments do not
        # contain a questioning_strategy field.

        self.questioning_strategy = (
            self.experiment_config.get(
                "questioning_strategy",
                "baseline"
            )
        )

        if self.questioning_strategy not in (
            "baseline",
            "ig_only",
            "ig_gini"
        ):

            raise ValueError(
                "Unsupported questioning strategy: "
                f"{self.questioning_strategy}"
            )

        self.records = []

        self.failed_records = []

        self.load_results()

    # ==============================================
    # 2. JSON loading helper
    # ==============================================

    @staticmethod
    def _load_json(file_path):

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    # ==============================================
    # 3. Load saved consultation results
    # ==============================================

    def load_results(self):

        self.records = []

        self.failed_records = []

        completed_ids = set()

        for file_path in sorted(
            self.cases_dir.glob("*.json")
        ):

            record = self._load_json(file_path)

            if record.get("status") != "success":

                raise ValueError(
                    f"Invalid successful record: "
                    f"{file_path}"
                )

            if (
                record["experiment_config"]
                != self.experiment_config
            ):

                raise ValueError(
                    f"Experiment configuration mismatch: "
                    f"{file_path}"
                )

            result = ConsultationResult.model_validate(
                record["result"]
            )

            case_id = result.case_id

            if case_id != record["case_id"]:

                raise ValueError(
                    f"Case ID mismatch: {file_path}"
                )

            if case_id in completed_ids:

                raise ValueError(
                    f"Duplicate case ID: {case_id}"
                )

            if not isinstance(
                record["result"]["judgment"]["same"],
                bool
            ):

                raise ValueError(
                    f"Invalid Judge output: {file_path}"
                )

            # Validate hybrid questioning history.

            self._validate_selection_history(
                record
            )

            completed_ids.add(case_id)

            self.records.append(record)

        # ------------------------------------------
        # Load unsuccessful consultation records.
        # ------------------------------------------

        failed_ids = set()

        for file_path in sorted(
            self.errors_dir.glob("*.json")
        ):

            record = self._load_json(file_path)

            if record.get("status") != "failed":

                raise ValueError(
                    f"Invalid error record: {file_path}"
                )

            if (
                record["experiment_config"]
                != self.experiment_config
            ):

                raise ValueError(
                    f"Error configuration mismatch: "
                    f"{file_path}"
                )

            case_id = record["case_id"]

            # A successful result takes precedence
            # over an older failed record.

            if case_id in completed_ids:

                continue

            if case_id in failed_ids:

                raise ValueError(
                    f"Duplicate failed case: {case_id}"
                )

            failed_ids.add(case_id)

            self.failed_records.append(record)

    # ==============================================
    # 4. Validate question-selection history
    # ==============================================

    def _validate_selection_history(
        self,
        record
    ):

        case_id = record["case_id"]

        history = record.get(
            "question_selection_history",
            []
        )

        if not isinstance(history, list):

            raise ValueError(
                f"Invalid selection history: {case_id}"
            )

        # Preserve compatibility with old and
        # new baseline experiment records.

        if self.questioning_strategy == "baseline":

            if history:

                raise ValueError(
                    "Baseline record contains "
                    f"hybrid selections: {case_id}"
                )

            return

        if "question_selection_history" not in record:

            raise ValueError(
                f"Missing hybrid history: {case_id}"
            )

        total_turns = record["result"][
            "total_turns"
        ]

        activation_turn = self.experiment_config[
            "hybrid_activation_turn"
        ]

        expected_turns = list(
            range(
                activation_turn,
                total_turns + 1
            )
        )

        parsed_history = [

            QuestionSelectionOutput.model_validate(
                entry
            )

            for entry in history
        ]

        actual_turns = [

            entry.turn_number

            for entry in parsed_history
        ]

        if actual_turns != expected_turns:

            raise ValueError(
                "Incomplete or invalid "
                f"selection turns: {case_id}"
            )

        conversation_history = record["result"][
            "conversation_history"
        ]

        prediction_history = record[
            "prediction_history"
        ]

        if (
            len(conversation_history) != total_turns
            or len(prediction_history) != total_turns
        ):

            raise ValueError(
                f"Incomplete consultation history: "
                f"{case_id}"
            )

        expected_history_turns = list(
            range(1, total_turns + 1)
        )

        if [
            item["turn_number"]
            for item in conversation_history
        ] != expected_history_turns:

            raise ValueError(
                f"Invalid conversation sequence: {case_id}"
            )

        if [
            item["turn"]
            for item in prediction_history
        ] != expected_history_turns:

            raise ValueError(
                f"Invalid prediction sequence: {case_id}"
            )

        ig_weight = self.experiment_config[
            "information_gain_weight"
        ]

        con_weight = self.experiment_config[
            "concentration_weight"
        ]

        for selection in parsed_history:

            if (
                selection.strategy
                != self.questioning_strategy
            ):

                raise ValueError(
                    f"Selection strategy mismatch: "
                    f"{case_id}"
                )

            turn = selection.turn_number

            selected = (
                selection.get_selected_question()
            )

            actual_question = (
                conversation_history[turn - 1]
                ["question"]
            )

            if (
                selected.candidate.question.strip()
                != actual_question.strip()
            ):

                raise ValueError(
                    "Selected question does not "
                    "match actual conversation: "
                    f"{case_id}, turn {turn}"
                )

            previous_predictions = (
                prediction_history[turn - 2]
                ["predictions"]
            )

            if (
                selection.prior_predictions.model_dump(
                    mode="json"
                )
                != previous_predictions
            ):

                raise ValueError(
                    "Prior diagnostic predictions "
                    f"do not match: {case_id}, "
                    f"turn {turn}"
                )

            for evaluated in (
                selection.evaluated_questions
            ):

                scores = evaluated.scores

                numeric_scores = [

                    value

                    for key, value
                    in scores.model_dump().items()

                    if key != "question_id"
                ]

                if not all(
                    math.isfinite(value)
                    for value in numeric_scores
                ):

                    raise ValueError(
                        f"Non-finite scores: "
                        f"{case_id}, turn {turn}"
                    )

                expected_score = (
                    ig_weight
                    * scores.information_gain

                    + con_weight
                    * scores.concentration
                )

                if not math.isclose(
                    scores.final_score,
                    expected_score,
                    rel_tol=1e-9,
                    abs_tol=1e-9
                ):

                    raise ValueError(
                        f"Invalid final score: "
                        f"{case_id}, turn {turn}"
                    )

    # ==============================================
    # 5. Statistical helper methods
    # ==============================================

    @staticmethod
    def _mean(values) -> Optional[float]:

        return mean(values) if values else None

    @staticmethod
    def _percentage(numerator, denominator):

        if denominator == 0:

            return None

        return numerator / denominator * 100

    @staticmethod
    def _normalize_disease(disease):

        return " ".join(
            disease.strip().casefold().split()
        )

    def _describe_values(self, values):

        return {

            "mean": self._mean(values),

            "median": (
                median(values)
                if values else None
            ),

            "minimum": (
                min(values)
                if values else None
            ),

            "maximum": (
                max(values)
                if values else None
            )

        }

    # ==============================================
    # 6. Diagnostic accuracy
    # ==============================================

    def calculate_diagnostic_metrics(self):

        completed = len(self.records)

        correct = sum(
            int(record["result"]["judgment"]["same"])
            for record in self.records
        )

        incorrect = completed - correct

        return {

            "completed_cases": completed,

            "correct_diagnoses": correct,

            "incorrect_diagnoses": incorrect,

            "top_1_accuracy_percent":
                self._percentage(correct, completed)

        }

    # ==============================================
    # 7. Consultation efficiency
    # ==============================================

    def calculate_turn_metrics(self):

        turns = [
            record["result"]["total_turns"]
            for record in self.records
        ]

        return {

            "total_turns": sum(turns),

            "mean_turns": self._mean(turns),

            "median_turns":
                median(turns) if turns else None,

            "minimum_turns":
                min(turns) if turns else None,

            "maximum_turns":
                max(turns) if turns else None

        }

    # ==============================================
    # 8. Diagnostic confidence analysis
    # ==============================================

    def calculate_confidence_metrics(self):

        all_confidences = []

        correct_confidences = []

        incorrect_confidences = []

        threshold = self.experiment_config[
            "confidence_threshold"
        ]

        high_confidence_incorrect = 0

        high_confidence_total = 0

        for record in self.records:

            result = record["result"]

            confidence = result[
                "final_diagnosis"
            ]["conf"]

            correct = result["judgment"]["same"]

            all_confidences.append(confidence)

            if correct:

                correct_confidences.append(
                    confidence
                )

            else:

                incorrect_confidences.append(
                    confidence
                )

            if confidence >= threshold:

                high_confidence_total += 1

                if not correct:

                    high_confidence_incorrect += 1

        return {

            "mean_final_confidence":
                self._mean(all_confidences),

            "median_final_confidence":
                median(all_confidences)
                if all_confidences else None,

            "mean_correct_confidence":
                self._mean(correct_confidences),

            "mean_incorrect_confidence":
                self._mean(incorrect_confidences),

            "minimum_final_confidence":
                min(all_confidences)
                if all_confidences else None,

            "maximum_final_confidence":
                max(all_confidences)
                if all_confidences else None,

            "high_confidence_cases":
                high_confidence_total,

            "high_confidence_incorrect_cases":
                high_confidence_incorrect,

            "high_confidence_error_rate_percent":
                self._percentage(
                    high_confidence_incorrect,
                    high_confidence_total
                )

        }

    # ==============================================
    # 9. Brier score
    # ==============================================

    def calculate_brier_score(self):

        if not self.records:

            return None

        squared_errors = []

        for record in self.records:

            result = record["result"]

            probability = (
                result["final_diagnosis"]["conf"]
                / 100.0
            )

            actual = int(
                result["judgment"]["same"]
            )

            squared_error = (
                probability - actual
            ) ** 2

            squared_errors.append(
                squared_error
            )

        return mean(squared_errors)

    # ==============================================
    # 10. Expected Calibration Error
    # ==============================================

    def calculate_ece(self, num_bins=10):

        if (
            not isinstance(num_bins, int)
            or num_bins < 1
        ):

            raise ValueError(
                "Number of bins must be positive."
            )

        if not self.records:

            return {

                "ece": None,

                "num_bins": num_bins,

                "calibration_bins": []

            }

        probabilities = []

        outcomes = []

        for record in self.records:

            result = record["result"]

            probabilities.append(
                result["final_diagnosis"]["conf"]
                / 100.0
            )

            outcomes.append(
                int(result["judgment"]["same"])
            )

        bins = [
            [] for _ in range(num_bins)
        ]

        for probability, outcome in zip(
            probabilities,
            outcomes
        ):

            bin_index = min(
                int(probability * num_bins),
                num_bins - 1
            )

            bins[bin_index].append(
                (probability, outcome)
            )

        total = len(probabilities)

        ece = 0.0

        calibration_bins = []

        for index, values in enumerate(bins):

            lower = index / num_bins

            upper = (index + 1) / num_bins

            count = len(values)

            if count == 0:

                calibration_bins.append({

                    "lower_bound": lower,

                    "upper_bound": upper,

                    "count": 0,

                    "mean_confidence": None,

                    "accuracy": None,

                    "calibration_gap": None

                })

                continue

            bin_confidence = mean(
                probability
                for probability, outcome in values
            )

            bin_accuracy = mean(
                outcome
                for probability, outcome in values
            )

            calibration_gap = abs(
                bin_confidence - bin_accuracy
            )

            ece += (
                count / total
            ) * calibration_gap

            calibration_bins.append({

                "lower_bound": lower,

                "upper_bound": upper,

                "count": count,

                "mean_confidence": bin_confidence,

                "accuracy": bin_accuracy,

                "calibration_gap": calibration_gap

            })

        return {

            "ece": ece,

            "num_bins": num_bins,

            "calibration_bins": calibration_bins

        }

    # ==============================================
    # 11. Termination analysis
    # ==============================================

    def calculate_termination_metrics(self):

        completed = len(self.records)

        max_turns = self.experiment_config[
            "max_turns"
        ]

        confidence_terminations = 0

        max_turn_terminations = 0

        actual_early_terminations = 0

        correct_early_terminations = 0

        incorrect_early_terminations = 0

        other_terminations = 0

        for record in self.records:

            result = record["result"]

            reason = result["termination_reason"]

            if reason == "confidence_threshold_reached":

                confidence_terminations += 1

            elif reason == "max_turns_reached":

                max_turn_terminations += 1

            else:

                other_terminations += 1

            if result["total_turns"] < max_turns:

                actual_early_terminations += 1

                if result["judgment"]["same"]:

                    correct_early_terminations += 1

                else:

                    incorrect_early_terminations += 1

        return {

            "confidence_based_terminations":
                confidence_terminations,

            "confidence_termination_rate_percent":
                self._percentage(
                    confidence_terminations,
                    completed
                ),

            "max_turn_terminations":
                max_turn_terminations,

            "max_turn_termination_rate_percent":
                self._percentage(
                    max_turn_terminations,
                    completed
                ),

            "actual_early_terminations":
                actual_early_terminations,

            "early_termination_rate_percent":
                self._percentage(
                    actual_early_terminations,
                    completed
                ),

            "correct_early_terminations":
                correct_early_terminations,

            "incorrect_early_terminations":
                incorrect_early_terminations,

            "early_termination_accuracy_percent":
                self._percentage(
                    correct_early_terminations,
                    actual_early_terminations
                ),

            "other_terminations":
                other_terminations

        }

    # ==============================================
    # 12. API usage and computational efficiency
    # ==============================================

    def calculate_computational_metrics(self):

        completed = len(self.records)

        usage_keys = [
            "total_requests",
            "successful_requests",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens"
        ]

        successful_usage = {

            key: sum(
                record["llm_usage"][key]
                for record in self.records
            )

            for key in usage_keys

        }

        failed_usage = {

            key: sum(
                record["llm_usage"][key]
                for record in self.failed_records
            )

            for key in usage_keys

        }

        elapsed_times = [

            record["elapsed_seconds"]

            for record in self.records
        ]

        total_requests = successful_usage[
            "total_requests"
        ]

        return {

            "successful_case_usage":
                successful_usage,

            "saved_failed_case_usage":
                failed_usage,

            "mean_requests_per_completed_case":
                total_requests / completed
                if completed else None,

            "mean_tokens_per_completed_case":
                successful_usage["total_tokens"]
                / completed
                if completed else None,

            "mean_elapsed_seconds_per_case":
                self._mean(elapsed_times),

            "median_elapsed_seconds_per_case":
                median(elapsed_times)
                if elapsed_times else None,

            "total_completed_case_seconds":
                sum(elapsed_times),

            "total_completed_case_minutes":
                sum(elapsed_times) / 60,

            "total_completed_case_hours":
                sum(elapsed_times) / 3600,

            "mean_elapsed_seconds_per_request":
                sum(elapsed_times) / total_requests
                if total_requests else None,

            "successful_request_rate_percent":
                self._percentage(
                    successful_usage[
                        "successful_requests"
                    ],
                    total_requests
                )

        }

    # ==============================================
    # 13. Operational reliability
    # ==============================================

    def calculate_reliability_metrics(self):

        completed = len(self.records)

        failed = len(self.failed_records)

        recorded_cases = completed + failed

        return {

            "recorded_unique_cases":
                recorded_cases,

            "completed_cases":
                completed,

            "failed_cases":
                failed,

            "completion_rate_among_recorded_cases_percent":
                self._percentage(
                    completed,
                    recorded_cases
                ),

            "failure_rate_among_recorded_cases_percent":
                self._percentage(
                    failed,
                    recorded_cases
                )

        }

    # ==============================================
    # 14. Diagnostic confidence evolution
    # ==============================================

    def calculate_confidence_evolution(self):

        turn_confidences = defaultdict(list)

        activation_turn = self.experiment_config[
            "specialist_activation_turn"
        ]

        for record in self.records:

            history = record["prediction_history"]

            expected_turns = list(
                range(
                    1,
                    record["result"]["total_turns"] + 1
                )
            )

            actual_turns = [
                entry["turn"]
                for entry in history
            ]

            if actual_turns != expected_turns:

                raise ValueError(
                    f"Invalid prediction history: "
                    f"{record['case_id']}"
                )

            for entry in history:

                turn = entry["turn"]

                predictions = entry[
                    "predictions"
                ]["predictions"]

                if not predictions:

                    raise ValueError(
                        "Empty historical predictions."
                    )

                highest_confidence = max(
                    diagnosis["conf"]
                    for diagnosis in predictions
                )

                if not 0 <= highest_confidence <= 100:

                    raise ValueError(
                        "Invalid historical confidence."
                    )

                turn_confidences[turn].append(
                    highest_confidence
                )

        evolution = []

        for turn in sorted(turn_confidences):

            confidences = turn_confidences[turn]

            phase = (
                "general"
                if turn < activation_turn
                else "specialist"
            )

            evolution.append({

                "turn": turn,

                "phase": phase,

                "number_of_cases":
                    len(confidences),

                "mean_highest_confidence":
                    mean(confidences),

                "median_highest_confidence":
                    median(confidences),

                "minimum_confidence":
                    min(confidences),

                "maximum_confidence":
                    max(confidences)

            })

        return evolution

    # ==============================================
    # 15. Specialist phase analysis
    # ==============================================

    def calculate_specialist_metrics(self):

        activation_turn = self.experiment_config[
            "specialist_activation_turn"
        ]

        general_cases = []

        specialist_cases = []

        for record in self.records:

            turns = record["result"]["total_turns"]

            if turns < activation_turn:

                general_cases.append(record)

            else:

                specialist_cases.append(record)

        general_correct = sum(
            int(record["result"]["judgment"]["same"])
            for record in general_cases
        )

        specialist_correct = sum(
            int(record["result"]["judgment"]["same"])
            for record in specialist_cases
        )

        return {

            "cases_terminated_before_specialists":
                len(general_cases),

            "cases_reached_specialist_phase":
                len(specialist_cases),

            "specialist_activation_rate_percent":
                self._percentage(
                    len(specialist_cases),
                    len(self.records)
                ),

            "general_only_accuracy_percent":
                self._percentage(
                    general_correct,
                    len(general_cases)
                ),

            "specialist_phase_accuracy_percent":
                self._percentage(
                    specialist_correct,
                    len(specialist_cases)
                )

        }

    # ==============================================
    # 16. Determine question-selection phase
    # ==============================================

    def _get_question_phase(self, turn):

        activation_turn = self.experiment_config[
            "specialist_activation_turn"
        ]

        # Turn 10 question still uses predictions
        # from the general physician at turn 9.
        #
        # Turn 11 question is the first one using
        # specialist-selected predictions.

        if turn <= activation_turn:

            return "general_informed"

        return "specialist_informed"

    # ==============================================
    # 17. Generate candidate-level evaluation rows
    # ==============================================

    def generate_question_selection_rows(self):

        rows = []

        for record in self.records:

            case_id = record["case_id"]

            final_correct = int(
                record["result"]["judgment"]["same"]
            )

            history = record.get(
                "question_selection_history",
                []
            )

            for selection in history:

                turn = selection["turn_number"]

                selected_id = selection[
                    "selected_question_id"
                ]

                prior_diseases = {

                    self._normalize_disease(
                        diagnosis["disease"]
                    )

                    for diagnosis in selection[
                        "prior_predictions"
                    ]["predictions"]
                }

                for evaluated in selection[
                    "evaluated_questions"
                ]:

                    candidate = evaluated[
                        "candidate"
                    ]

                    scores = evaluated["scores"]

                    simulations = evaluated[
                        "hypothetical_predictions"
                    ]

                    yes_predictions = simulations[
                        "yes_predictions"
                    ]["predictions"]

                    no_predictions = simulations[
                        "no_predictions"
                    ]["predictions"]

                    yes_diseases = {

                        self._normalize_disease(
                            diagnosis["disease"]
                        )

                        for diagnosis in yes_predictions
                    }

                    no_diseases = {

                        self._normalize_disease(
                            diagnosis["disease"]
                        )

                        for diagnosis in no_predictions
                    }

                    new_yes_diseases = (
                        yes_diseases - prior_diseases
                    )

                    new_no_diseases = (
                        no_diseases - prior_diseases
                    )

                    new_diseases = (
                        new_yes_diseases
                        | new_no_diseases
                    )

                    selected = int(
                        candidate["question_id"]
                        == selected_id
                    )

                    rows.append({

                        "case_id": case_id,

                        "turn": turn,

                        "phase":
                            self._get_question_phase(
                                turn
                            ),

                        "strategy":
                            selection["strategy"],

                        "question_id":
                            candidate["question_id"],

                        "source":
                            candidate["source"],

                        "question":
                            candidate["question"],

                        "leading_disease":
                            candidate.get(
                                "leading_disease"
                            ),

                        "alternative_disease":
                            candidate.get(
                                "alternative_disease"
                            ),

                        "selected": selected,

                        "prior_entropy":
                            scores["prior_entropy"],

                        "yes_entropy":
                            scores["yes_entropy"],

                        "no_entropy":
                            scores["no_entropy"],

                        "expected_entropy":
                            scores["expected_entropy"],

                        "information_gain":
                            scores["information_gain"],

                        "gini_yes":
                            scores["gini_yes"],

                        "gini_no":
                            scores["gini_no"],

                        "concentration":
                            scores["concentration"],

                        "final_score":
                            scores["final_score"],

                        "negative_information_gain":
                            int(
                                scores["information_gain"]
                                < 0
                            ),

                        "new_disease_count_yes":
                            len(new_yes_diseases),

                        "new_disease_count_no":
                            len(new_no_diseases),

                        "unique_new_disease_count":
                            len(new_diseases),

                        "new_disease_labels":
                            " | ".join(
                                sorted(new_diseases)
                            ),

                        "final_case_correct":
                            final_correct

                    })

        return rows

    # ==============================================
    # 18. Aggregate question-selection statistics
    # ==============================================

    def _aggregate_question_rows(self, rows):

        selected_rows = [
            row for row in rows
            if row["selected"]
        ]

        rejected_rows = [
            row for row in rows
            if not row["selected"]
        ]

        total_candidates = len(rows)

        selection_turns = len(selected_rows)

        selection_counts = {

            question_id: sum(
                row["question_id"] == question_id
                for row in selected_rows
            )

            for question_id in [
                "Q1", "Q2", "Q3"
            ]
        }

        selection_percentages = {

            question_id: self._percentage(
                count,
                selection_turns
            )

            for question_id, count
            in selection_counts.items()
        }

        negative_candidates = sum(
            row["negative_information_gain"]
            for row in rows
        )

        negative_selected = sum(
            row["negative_information_gain"]
            for row in selected_rows
        )

        def average_metric(group, key):

            return self._mean([
                row[key]
                for row in group
            ])

        return {

            "number_of_cases":
                len({
                    row["case_id"]
                    for row in rows
                }),

            "total_selection_turns":
                selection_turns,

            "total_candidate_questions":
                total_candidates,

            "total_hypothetical_simulations":
                total_candidates * 2,

            "selection_counts":
                selection_counts,

            "selection_percentages":
                selection_percentages,

            "information_gain_statistics":
                self._describe_values([
                    row["information_gain"]
                    for row in rows
                ]),

            "concentration_statistics":
                self._describe_values([
                    row["concentration"]
                    for row in rows
                ]),

            "final_score_statistics":
                self._describe_values([
                    row["final_score"]
                    for row in rows
                ]),

            "mean_gini_yes":
                average_metric(
                    rows,
                    "gini_yes"
                ),

            "mean_gini_no":
                average_metric(
                    rows,
                    "gini_no"
                ),

            "mean_selected_information_gain":
                average_metric(
                    selected_rows,
                    "information_gain"
                ),

            "mean_rejected_information_gain":
                average_metric(
                    rejected_rows,
                    "information_gain"
                ),

            "mean_selected_concentration":
                average_metric(
                    selected_rows,
                    "concentration"
                ),

            "mean_rejected_concentration":
                average_metric(
                    rejected_rows,
                    "concentration"
                ),

            "mean_selected_score":
                average_metric(
                    selected_rows,
                    "final_score"
                ),

            "mean_rejected_score":
                average_metric(
                    rejected_rows,
                    "final_score"
                ),

            "negative_ig_candidates":
                negative_candidates,

            "negative_ig_selections":
                negative_selected,

            "negative_ig_candidate_percentage":
                self._percentage(
                    negative_candidates,
                    total_candidates
                ),

            "negative_ig_selection_percentage":
                self._percentage(
                    negative_selected,
                    selection_turns
                )

        }

    # ==============================================
    # 19. Overall hybrid question-selection metrics
    # ==============================================

    def calculate_question_selection_metrics(
        self,
        rows=None
    ):

        if rows is None:

            rows = (
                self.generate_question_selection_rows()
            )

        metrics = self._aggregate_question_rows(
            rows
        )

        metrics["questioning_strategy"] = (
            self.questioning_strategy
        )

        metrics["hybrid_enabled"] = (
            self.questioning_strategy != "baseline"
        )

        metrics["cases_with_hybrid_selection"] = (
            metrics["number_of_cases"]
        )

        metrics["mean_selection_turns_per_completed_case"] = (

            metrics["total_selection_turns"]
            / len(self.records)

            if self.records else None
        )

        return metrics

    # ==============================================
    # 20. Metrics for individual candidate types
    # ==============================================

    def calculate_question_type_metrics(
        self,
        rows=None
    ):

        if rows is None:

            rows = (
                self.generate_question_selection_rows()
            )

        results = []

        total_selections = sum(
            row["selected"]
            for row in rows
        )

        for question_id in [
            "Q1", "Q2", "Q3"
        ]:

            group = [

                row for row in rows

                if row["question_id"] == question_id
            ]

            selected_group = [

                row for row in group

                if row["selected"]
            ]

            negative_count = sum(
                row["negative_information_gain"]
                for row in group
            )

            results.append({

                "question_id": question_id,

                "source": (
                    "existing"
                    if question_id == "Q3"
                    else "discriminatory"
                ),

                "times_generated":
                    len(group),

                "times_selected":
                    len(selected_group),

                "selection_frequency_percent":
                    self._percentage(
                        len(selected_group),
                        total_selections
                    ),

                "selection_rate_percent":
                    self._percentage(
                        len(selected_group),
                        len(group)
                    ),

                "mean_information_gain":
                    self._mean([
                        row["information_gain"]
                        for row in group
                    ]),

                "mean_concentration":
                    self._mean([
                        row["concentration"]
                        for row in group
                    ]),

                "mean_final_score":
                    self._mean([
                        row["final_score"]
                        for row in group
                    ]),

                "mean_score_when_selected":
                    self._mean([
                        row["final_score"]
                        for row in selected_group
                    ]),

                "negative_ig_count":
                    negative_count,

                "negative_ig_percentage":
                    self._percentage(
                        negative_count,
                        len(group)
                    ),

                "mean_new_disease_labels":
                    self._mean([
                        row["unique_new_disease_count"]
                        for row in group
                    ])

            })

        return results

    # ==============================================
    # 21. Turn-wise question-selection analysis
    # ==============================================

    def calculate_question_selection_evolution(
        self,
        rows=None
    ):

        if rows is None:

            rows = (
                self.generate_question_selection_rows()
            )

        turn_groups = defaultdict(list)

        for row in rows:

            turn_groups[
                row["turn"]
            ].append(row)

        evolution = []

        for turn in sorted(turn_groups):

            group = turn_groups[turn]

            metrics = self._aggregate_question_rows(
                group
            )

            counts = metrics[
                "selection_counts"
            ]

            percentages = metrics[
                "selection_percentages"
            ]

            evolution.append({

                "turn": turn,

                "phase":
                    self._get_question_phase(turn),

                "number_of_cases":
                    metrics["number_of_cases"],

                "selection_turns":
                    metrics["total_selection_turns"],

                "candidate_questions":
                    metrics["total_candidate_questions"],

                "q1_selected":
                    counts["Q1"],

                "q2_selected":
                    counts["Q2"],

                "q3_selected":
                    counts["Q3"],

                "q1_selection_percent":
                    percentages["Q1"],

                "q2_selection_percent":
                    percentages["Q2"],

                "q3_selection_percent":
                    percentages["Q3"],

                "mean_candidate_information_gain":
                    metrics[
                        "information_gain_statistics"
                    ]["mean"],

                "mean_selected_information_gain":
                    metrics[
                        "mean_selected_information_gain"
                    ],

                "mean_rejected_information_gain":
                    metrics[
                        "mean_rejected_information_gain"
                    ],

                "mean_selected_concentration":
                    metrics[
                        "mean_selected_concentration"
                    ],

                "mean_rejected_concentration":
                    metrics[
                        "mean_rejected_concentration"
                    ],

                "mean_selected_score":
                    metrics["mean_selected_score"],

                "mean_rejected_score":
                    metrics["mean_rejected_score"],

                "negative_ig_candidate_percentage":
                    metrics[
                        "negative_ig_candidate_percentage"
                    ],

                "negative_ig_selection_percentage":
                    metrics[
                        "negative_ig_selection_percentage"
                    ]

            })

        return evolution

    # ==============================================
    # 22. Phase-wise hybrid questioning analysis
    # ==============================================

    def calculate_question_phase_metrics(
        self,
        rows=None
    ):

        if rows is None:

            rows = (
                self.generate_question_selection_rows()
            )

        phase_metrics = {}

        for phase in [
            "general_informed",
            "specialist_informed"
        ]:

            group = [

                row for row in rows

                if row["phase"] == phase
            ]

            phase_metrics[phase] = (
                self._aggregate_question_rows(
                    group
                )
            )

        return phase_metrics

    # ==============================================
    # 23. Hypothetical disease-label exploration
    # ==============================================

    def calculate_hypothetical_exploration_metrics(
        self,
        rows=None
    ):

        if rows is None:

            rows = (
                self.generate_question_selection_rows()
            )

        selected_rows = [

            row for row in rows

            if row["selected"]
        ]

        rejected_rows = [

            row for row in rows

            if not row["selected"]
        ]

        total_simulations = len(rows) * 2

        yes_with_new_diseases = sum(
            row["new_disease_count_yes"] > 0
            for row in rows
        )

        no_with_new_diseases = sum(
            row["new_disease_count_no"] > 0
            for row in rows
        )

        simulations_with_new_diseases = (
            yes_with_new_diseases
            + no_with_new_diseases
        )

        candidates_with_new_diseases = sum(
            row["unique_new_disease_count"] > 0
            for row in rows
        )

        total_new_label_entries = sum(

            row["new_disease_count_yes"]
            + row["new_disease_count_no"]

            for row in rows
        )

        selected_with_new_diseases = sum(
            row["unique_new_disease_count"] > 0
            for row in selected_rows
        )

        return {

            "total_hypothetical_simulations":
                total_simulations,

            "simulations_with_new_disease_labels":
                simulations_with_new_diseases,

            "simulation_exploration_rate_percent":
                self._percentage(
                    simulations_with_new_diseases,
                    total_simulations
                ),

            "candidates_with_new_disease_labels":
                candidates_with_new_diseases,

            "candidate_exploration_rate_percent":
                self._percentage(
                    candidates_with_new_diseases,
                    len(rows)
                ),

            "selected_candidates_with_new_labels":
                selected_with_new_diseases,

            "selected_candidate_exploration_rate_percent":
                self._percentage(
                    selected_with_new_diseases,
                    len(selected_rows)
                ),

            "total_new_disease_label_entries":
                total_new_label_entries,

            "mean_new_labels_per_simulation":
                total_new_label_entries
                / total_simulations
                if total_simulations else None,

            "mean_unique_new_labels_per_candidate":
                self._mean([
                    row["unique_new_disease_count"]
                    for row in rows
                ]),

            "mean_unique_new_labels_selected":
                self._mean([
                    row["unique_new_disease_count"]
                    for row in selected_rows
                ]),

            "mean_unique_new_labels_rejected":
                self._mean([
                    row["unique_new_disease_count"]
                    for row in rejected_rows
                ])

        }

    # ==============================================
    # 24. Nominal computational overhead
    # ==============================================

    def calculate_hybrid_overhead_metrics(self):

        activation_turn = self.experiment_config[
            "specialist_activation_turn"
        ]

        specialist_count = len(
            self.experiment_config["specialists"]
        )

        baseline_nominal_requests = 0

        total_selection_turns = 0

        actual_requests = 0

        for record in self.records:

            turns = record["result"][
                "total_turns"
            ]

            general_turns = min(
                turns,
                activation_turn - 1
            )

            specialist_turns = max(
                0,
                turns - activation_turn + 1
            )

            baseline_nominal_requests += (

                5 * general_turns

                + (6 + specialist_count)
                * specialist_turns

                - 1
            )

            total_selection_turns += len(
                record.get(
                    "question_selection_history",
                    []
                )
            )

            actual_requests += record[
                "llm_usage"
            ]["total_requests"]

        simulations_per_turn = (
            self.experiment_config.get(
                "num_hypothetical_simulations",
                0
            )
        )

        discriminatory_requests = (
            total_selection_turns
        )

        hypothetical_requests = (
            total_selection_turns
            * simulations_per_turn
        )

        additional_nominal_requests = (
            discriminatory_requests
            + hypothetical_requests
        )

        total_nominal_requests = (
            baseline_nominal_requests
            + additional_nominal_requests
        )

        return {

            "total_hybrid_selection_turns":
                total_selection_turns,

            "baseline_nominal_requests_same_turns":
                baseline_nominal_requests,

            "nominal_discriminatory_requests":
                discriminatory_requests,

            "nominal_hypothetical_requests":
                hypothetical_requests,

            "additional_nominal_requests":
                additional_nominal_requests,

            "total_nominal_requests":
                total_nominal_requests,

            "actual_requests":
                actual_requests,

            "actual_minus_nominal_requests":
                actual_requests
                - total_nominal_requests,

            "nominal_overhead_percent":
                self._percentage(
                    additional_nominal_requests,
                    baseline_nominal_requests
                ),

            "mean_additional_nominal_requests_per_case":
                additional_nominal_requests
                / len(self.records)
                if self.records else None

        }

    # ==============================================
    # 25. Generate complete evaluation report
    # ==============================================

    def evaluate(self, num_bins=10):

        calibration = self.calculate_ece(
            num_bins=num_bins
        )

        question_rows = (
            self.generate_question_selection_rows()
        )

        report = {

            "experiment_id":
                self.experiment_dir.name,

            "experiment_config":
                self.experiment_config,

            "questioning_strategy":
                self.questioning_strategy,

            "diagnostic_performance":
                self.calculate_diagnostic_metrics(),

            "consultation_efficiency":
                self.calculate_turn_metrics(),

            "confidence_analysis":
                self.calculate_confidence_metrics(),

            "confidence_calibration": {

                "brier_score":
                    self.calculate_brier_score(),

                "expected_calibration_error":
                    calibration["ece"],

                "num_bins":
                    calibration["num_bins"],

                "calibration_bins":
                    calibration["calibration_bins"]

            },

            "termination_analysis":
                self.calculate_termination_metrics(),

            "computational_efficiency":
                self.calculate_computational_metrics(),

            "operational_reliability":
                self.calculate_reliability_metrics(),

            "specialist_analysis":
                self.calculate_specialist_metrics(),

            "confidence_evolution":
                self.calculate_confidence_evolution(),

            # --------------------------------------
            # Hybrid evaluation metrics
            # --------------------------------------

            "question_selection_analysis":
                self.calculate_question_selection_metrics(
                    question_rows
                ),

            "question_type_analysis":
                self.calculate_question_type_metrics(
                    question_rows
                ),

            "question_selection_evolution":
                self.calculate_question_selection_evolution(
                    question_rows
                ),

            "question_phase_analysis":
                self.calculate_question_phase_metrics(
                    question_rows
                ),

            "hypothetical_exploration_analysis":
                self.calculate_hypothetical_exploration_metrics(
                    question_rows
                ),

            "hybrid_computational_overhead":
                self.calculate_hybrid_overhead_metrics()

        }

        return report

    # ==============================================
    # 26. Generate patient-level evaluation rows
    # ==============================================

    def generate_case_rows(self):

        rows = []

        for record in self.records:

            result = record["result"]

            diagnosis = result["final_diagnosis"]

            usage = record["llm_usage"]

            rows.append({

                "case_id":
                    record["case_id"],

                "ground_truth":
                    " | ".join(record["ground_truth"]),

                "predicted_diagnosis":
                    diagnosis["disease"],

                "confidence":
                    diagnosis["conf"],

                "correct":
                    int(result["judgment"]["same"]),

                "total_turns":
                    result["total_turns"],

                "termination_reason":
                    result["termination_reason"],

                "total_requests":
                    usage["total_requests"],

                "successful_requests":
                    usage["successful_requests"],

                "prompt_tokens":
                    usage["prompt_tokens"],

                "completion_tokens":
                    usage["completion_tokens"],

                "total_tokens":
                    usage["total_tokens"],

                "elapsed_seconds":
                    record["elapsed_seconds"]

            })

        return rows

    # ==============================================
    # 27. CSV export helper
    # ==============================================

    @staticmethod
    def _save_csv(rows, file_path, fieldnames):

        with open(
            file_path,
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(rows)

    # ==============================================
    # 28. Save all evaluation outputs
    # ==============================================

    def save_evaluation(self, report):

        self.evaluation_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ------------------------------------------
        # Complete statistical report
        # ------------------------------------------

        report_path = (
            self.evaluation_dir
            / "evaluation_report.json"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        # ------------------------------------------
        # Original patient-level CSV
        # ------------------------------------------

        self._save_csv(
            rows=self.generate_case_rows(),

            file_path=(
                self.evaluation_dir
                / "case_metrics.csv"
            ),

            fieldnames=[
                "case_id",
                "ground_truth",
                "predicted_diagnosis",
                "confidence",
                "correct",
                "total_turns",
                "termination_reason",
                "total_requests",
                "successful_requests",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "elapsed_seconds"
            ]
        )

        # ------------------------------------------
        # Original confidence evolution CSV
        # ------------------------------------------

        self._save_csv(
            rows=report["confidence_evolution"],

            file_path=(
                self.evaluation_dir
                / "confidence_evolution.csv"
            ),

            fieldnames=[
                "turn",
                "phase",
                "number_of_cases",
                "mean_highest_confidence",
                "median_highest_confidence",
                "minimum_confidence",
                "maximum_confidence"
            ]
        )

        # ------------------------------------------
        # Original calibration CSV
        # ------------------------------------------

        self._save_csv(
            rows=report[
                "confidence_calibration"
            ]["calibration_bins"],

            file_path=(
                self.evaluation_dir
                / "calibration.csv"
            ),

            fieldnames=[
                "lower_bound",
                "upper_bound",
                "count",
                "mean_confidence",
                "accuracy",
                "calibration_gap"
            ]
        )

        # ------------------------------------------
        # New candidate-level CSV
        # ------------------------------------------

        self._save_csv(
            rows=(
                self.generate_question_selection_rows()
            ),

            file_path=(
                self.evaluation_dir
                / "question_selection_metrics.csv"
            ),

            fieldnames=[
                "case_id",
                "turn",
                "phase",
                "strategy",
                "question_id",
                "source",
                "question",
                "leading_disease",
                "alternative_disease",
                "selected",
                "prior_entropy",
                "yes_entropy",
                "no_entropy",
                "expected_entropy",
                "information_gain",
                "gini_yes",
                "gini_no",
                "concentration",
                "final_score",
                "negative_information_gain",
                "new_disease_count_yes",
                "new_disease_count_no",
                "unique_new_disease_count",
                "new_disease_labels",
                "final_case_correct"
            ]
        )

        # ------------------------------------------
        # New turn-wise question selection CSV
        # ------------------------------------------

        self._save_csv(
            rows=report[
                "question_selection_evolution"
            ],

            file_path=(
                self.evaluation_dir
                / "question_selection_evolution.csv"
            ),

            fieldnames=[
                "turn",
                "phase",
                "number_of_cases",
                "selection_turns",
                "candidate_questions",
                "q1_selected",
                "q2_selected",
                "q3_selected",
                "q1_selection_percent",
                "q2_selection_percent",
                "q3_selection_percent",
                "mean_candidate_information_gain",
                "mean_selected_information_gain",
                "mean_rejected_information_gain",
                "mean_selected_concentration",
                "mean_rejected_concentration",
                "mean_selected_score",
                "mean_rejected_score",
                "negative_ig_candidate_percentage",
                "negative_ig_selection_percentage"
            ]
        )

        # ------------------------------------------
        # New question-type summary CSV
        # ------------------------------------------

        self._save_csv(
            rows=report[
                "question_type_analysis"
            ],

            file_path=(
                self.evaluation_dir
                / "question_selection_summary.csv"
            ),

            fieldnames=[
                "question_id",
                "source",
                "times_generated",
                "times_selected",
                "selection_frequency_percent",
                "selection_rate_percent",
                "mean_information_gain",
                "mean_concentration",
                "mean_final_score",
                "mean_score_when_selected",
                "negative_ig_count",
                "negative_ig_percentage",
                "mean_new_disease_labels"
            ]
        )

        return self.evaluation_dir

    # ==============================================
    # 29. Display formatted evaluation report
    # ==============================================

    def display_report(self, report):

        def print_value(key, value):

            label = key.replace(
                "_",
                " "
            ).capitalize()

            if value is None:

                print(f"{label}: N/A")

            elif isinstance(value, float):

                print(f"{label}: {value:.4f}")

            elif isinstance(value, dict):

                print(f"\n{label}:")

                for nested_key, nested_value in (
                    value.items()
                ):

                    print_value(
                        nested_key,
                        nested_value
                    )

            else:

                print(f"{label}: {value}")

        print("\n" + "=" * 70)

        print("MEDXAGENT — EVALUATION REPORT")

        print("=" * 70)

        print(
            f"Experiment: {report['experiment_id']}"
        )

        print(
            "Questioning strategy: "
            f"{self.questioning_strategy}"
        )

        sections = [

            "diagnostic_performance",

            "consultation_efficiency",

            "confidence_analysis",

            "confidence_calibration",

            "termination_analysis",

            "computational_efficiency",

            "operational_reliability",

            "specialist_analysis"

        ]

        if self.questioning_strategy != "baseline":

            sections.extend([

                "question_selection_analysis",

                "question_phase_analysis",

                "hypothetical_exploration_analysis",

                "hybrid_computational_overhead"

            ])

        for section in sections:

            print("\n" + "-" * 70)

            print(
                section.replace("_", " ").upper()
            )

            print("-" * 70)

            for key, value in report[section].items():

                if key == "calibration_bins":

                    continue

                print_value(key, value)

        # ------------------------------------------
        # Display diagnostic confidence evolution
        # ------------------------------------------

        print("\n" + "-" * 70)

        print("TURN-WISE CONFIDENCE EVOLUTION")

        print("-" * 70)

        for row in report["confidence_evolution"]:

            print(
                f"Turn {row['turn']:2d} | "
                f"{row['phase']:10s} | "
                f"Cases: {row['number_of_cases']:4d} | "
                f"Mean confidence: "
                f"{row['mean_highest_confidence']:.2f}%"
            )

        # ------------------------------------------
        # Display hybrid question-type analysis
        # ------------------------------------------

        if self.questioning_strategy != "baseline":

            print("\n" + "-" * 70)

            print("QUESTION TYPE ANALYSIS")

            print("-" * 70)

            for row in report[
                "question_type_analysis"
            ]:

                print(
                    f"\n{row['question_id']} "
                    f"({row['source']})"
                )

                for key, value in row.items():

                    if key in (
                        "question_id",
                        "source"
                    ):

                        continue

                    print_value(key, value)

            # --------------------------------------
            # Display turn-wise question selection
            # --------------------------------------

            print("\n" + "-" * 70)

            print("TURN-WISE QUESTION SELECTION")

            print("-" * 70)

            for row in report[
                "question_selection_evolution"
            ]:

                print(
                    f"Turn {row['turn']:2d} | "
                    f"{row['phase']} | "
                    f"Cases: {row['number_of_cases']} | "
                    f"Q1: {row['q1_selected']} | "
                    f"Q2: {row['q2_selected']} | "
                    f"Q3: {row['q3_selected']} | "
                    f"Selected score: "
                    f"{row['mean_selected_score']:.4f}"
                )

        print("\n" + "=" * 70)

        print("LLM API CALLS FOR EVALUATION: 0")

        print("=" * 70)


# ==================================================
# 30. Command-line execution
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Offline evaluation of saved "
            "MeDxAgent experiments."
        )
    )

    parser.add_argument(
        "--experiment-dir",
        required=True,
        help=(
            "Path or name of the experiment "
            "directory."
        )
    )

    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help=(
            "Number of confidence "
            "calibration bins."
        )
    )

    args = parser.parse_args()

    if args.bins < 1:

        parser.error(
            "--bins must be positive."
        )

    experiment_dir = Path(
        args.experiment_dir
    )

    # Accept a complete directory path or
    # just the experiment directory name.

    if not experiment_dir.is_dir():

        experiment_dir = (
            BASE_DIR
            / "results"
            / args.experiment_dir
        )

    evaluator = Evaluator(
        experiment_dir=experiment_dir
    )

    report = evaluator.evaluate(
        num_bins=args.bins
    )

    evaluator.display_report(report)

    output_dir = evaluator.save_evaluation(
        report
    )

    print(
        f"\nEvaluation files saved to: "
        f"{output_dir}"
    )


if __name__ == "__main__":

    main()
