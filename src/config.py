from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
OUTPUTS_DIR = BASE_DIR / "outputs"

TOPICS = ["plant_cell", "solar_system", "water_cycle", "human_heart"]
DEFAULT_TOPIC = "plant_cell"

TOPIC_QUERIES = {
    "plant_cell": "simple labeled diagram of plant cell educational",
    "solar_system": "simple labeled diagram of solar system educational",
    "water_cycle": "simple labeled diagram of water cycle educational",
    "human_heart": "simple labeled diagram of human heart educational",
}

TOPIC_PROMPTS = {
    "plant_cell": "simple labeled diagram of plant cell for students, white background, educational",
    "solar_system": "simple labeled diagram of solar system for students, white background, educational",
    "water_cycle": "simple labeled diagram of water cycle for students, white background, educational",
    "human_heart": "simple labeled diagram of human heart for students, white background, educational",
}

GAN_NOISE_DIM = 100
IMAGE_SIZE = 64
