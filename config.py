
import os
from pathlib import Path
from dotenv import load_dotenv


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "data.csv"

load_dotenv(BASE_DIR / ".env")


# ==================================================
# 2. LLM CONFIGURATION
# ==================================================

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "nvidia/nemotron-3-ultra-550b-a55b:free"
)

TEMPERATURE = 0.0

MAX_TOKENS = 4096


# ==================================================
# 3. CONSULTATION CONFIGURATION
# ==================================================

MAX_TURNS = 20

SPECIALIST_ACTIVATION_TURN = 10

CONFIDENCE_THRESHOLD = 95

TOP_K_DIAGNOSES = 3

EARLY_STOPPING = True

FIRST_QUESTION = "What is your age and sex?"


# ==================================================
# 4. QUESTIONING STRATEGIES
# ==================================================

QUESTIONING_STRATEGIES = (
    "baseline",
    "ig_only",
    "ig_gini"
)

QUESTIONING_STRATEGY = "baseline"

HYBRID_ACTIVATION_TURN = 2


# ==================================================
# 5. CANDIDATE QUESTION CONFIGURATION
# ==================================================

NUM_DISCRIMINATORY_QUESTIONS = 2

NUM_EXISTING_QUESTIONS = 1

NUM_CANDIDATE_QUESTIONS = (
    NUM_DISCRIMINATORY_QUESTIONS
    + NUM_EXISTING_QUESTIONS
)

HYPOTHETICAL_ANSWERS = ("Yes", "No")

NUM_HYPOTHETICAL_SIMULATIONS = (
    NUM_CANDIDATE_QUESTIONS
    * len(HYPOTHETICAL_ANSWERS)
)


# ==================================================
# 6. MODIFIED DEIG CONFIGURATION
# ==================================================

# Preserve the relative weights from MedClarify
# after removing Semantic Divergence.

INFORMATION_GAIN_WEIGHT = 10 / 13

CONCENTRATION_WEIGHT = 3 / 13

# Equal weighting of hypothetical outcomes.

YES_OUTCOME_WEIGHT = 0.5

NO_OUTCOME_WEIGHT = 0.5


# ==================================================
# 7. SPECIALIST ENSEMBLE
# ==================================================

SPECIALISTS = [
    "Cardiology",
    "Pulmonology",
    "Gastroenterology",
    "Neurology",
    "Endocrinology",
    "Nephrology",
    "Rheumatology",
    "Haematology",
    "Dermatology"
]



# print(OPENROUTER_API_KEY)