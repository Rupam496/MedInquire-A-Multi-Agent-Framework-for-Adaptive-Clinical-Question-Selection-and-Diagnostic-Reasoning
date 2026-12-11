
# utils/data_loader.py

import csv
from pathlib import Path
from typing import List

from config import DATA_PATH
from schemas import PatientCase


class DataLoader:

    REQUIRED_COLUMNS = [
        "Case Information",
        "Physical Examination",
        "Diagnostic Tests",
        "Final Diagnosis"
    ]

    def __init__(self, file_path=DATA_PATH):

        self.file_path = Path(file_path)
        self.cases: List[PatientCase] = []

        self._load_data()

    # ==============================================
    # 1. Load all patient cases from CSV
    # ==============================================

    def _load_data(self):

        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        with open(
            self.file_path,
            mode="r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            self._validate_columns(reader.fieldnames)

            for index, row in enumerate(reader, start=1):

                for column in self.REQUIRED_COLUMNS:
                    if not (row.get(column) or "").strip():
                        raise ValueError(
                            f"Missing value in case {index}: "
                            f"{column}"
                        )

                patient_case = PatientCase(
                    case_id=f"case_{index:04d}",

                    case_information=row[
                        "Case Information"
                    ].strip(),

                    physical_examination=row[
                        "Physical Examination"
                    ].strip(),

                    diagnostic_tests=row[
                        "Diagnostic Tests"
                    ].strip(),

                    ground_truth=[
                        row["Final Diagnosis"].strip()
                    ]
                )

                self.cases.append(patient_case)

    # ==============================================
    # 2. Validate CSV column names
    # ==============================================

    def _validate_columns(self, columns):

        if columns is None:
            raise ValueError("CSV file has no header.")

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: "
                f"{missing_columns}"
            )

    # ==============================================
    # 3. Retrieve all patient cases
    # ==============================================

    def get_all_cases(self) -> List[PatientCase]:

        return self.cases.copy()

    # ==============================================
    # 4. Retrieve a patient case using index
    # ==============================================

    def get_case(self, index: int) -> PatientCase:

        if index < 0 or index >= len(self.cases):
            raise IndexError(
                f"Invalid case index: {index}"
            )

        return self.cases[index]

    # ==============================================
    # 5. Retrieve a patient case using case ID
    # ==============================================

    def get_case_by_id(self, case_id: str) -> PatientCase:

        for case in self.cases:

            if case.case_id == case_id:
                return case

        raise ValueError(
            f"Patient case not found: {case_id}"
        )

    # ==============================================
    # 6. Retrieve total number of cases
    # ==============================================

    def get_total_cases(self) -> int:

        return len(self.cases)

    # ==============================================
    # 7. Retrieve a range of patient cases
    # ==============================================

    def get_cases(
        self,
        start: int,
        end: int
    ) -> List[PatientCase]:

        if not 0 <= start <= end <= len(self.cases):
            raise IndexError("Invalid case range.")

        return self.cases[start:end]
