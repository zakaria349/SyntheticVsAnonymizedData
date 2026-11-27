"""Project configuration: paths, random seed, and column definitions."""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
DATA_RELEASES = DATA / "releases"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
AGE_BIN = 10

TRAIN_CSV = DATA / "train.csv"
TEST_CSV = DATA / "test.csv"

# VAE
LATENT_DIM = 8
HIDDEN_DIM = 128
EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
BETA = 1.0

# Reproducibility
SEED = 349
TEST_SIZE = 0.30
N_BOOTSTRAP = 1000

# Columns
TARGET = "income"  # 1 if income > 50K, else 0

NUMERIC = ["age", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]

# fnlwgt is a census sampling weight; education-num duplicates education
DROP = ["fnlwgt", "education-num"]

# Columns generalized by k-anonymization
QUASI_IDENTIFIERS = ["age", "sex", "race", "marital-status", "native-country"]

# Experiment settings
K_VALUES = [5, 10, 25]


def make_dirs():
    """Create all project directories if they do not exist."""
    for folder in (DATA, DATA_RELEASES, MODELS, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)

