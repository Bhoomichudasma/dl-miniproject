from __future__ import annotations

import pandas as pd


def _quality_label(available: bool, level_when_available: str, level_when_missing: str) -> str:
    return level_when_available if available else level_when_missing


def build_comparison_table(
    gan_generation_time: float | None,
    diffusion_generation_time: float | None,
    gan_checkpoint_exists: bool,
    gan_training_time: float | None,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Metric": [
                "Image clarity",
                "Structure accuracy",
                "Educational usefulness",
                "Generation time",
                "Training time",
            ],
            "GAN": [
                _quality_label(gan_checkpoint_exists, "Medium", "Not trained"),
                _quality_label(gan_checkpoint_exists, "Medium", "Not trained"),
                _quality_label(gan_checkpoint_exists, "Good for demo", "Not trained"),
                f"{gan_generation_time:.2f} sec" if gan_generation_time is not None else "N/A",
                f"{gan_training_time:.2f} sec" if gan_training_time is not None else "Required",
            ],
            "Diffusion": [
                "High",
                "High",
                "Very good",
                f"{diffusion_generation_time:.2f} sec" if diffusion_generation_time is not None else "N/A",
                "None",
            ],
        }
    )
