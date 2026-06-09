"""Central configuration: paths, directories, and hyperparameters for the toxic comment classifier."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
TEST_LABELS_CSV = DATA_DIR / "test_labels.csv"

MODEL_PATH = MODELS_DIR / "toxic_model.keras"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.pkl"

LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

MAX_FEATURES = 20000
MAX_LEN = 200
EMBEDDING_DIM = 128
BATCH_SIZE = 256
EPOCHS = 5
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
