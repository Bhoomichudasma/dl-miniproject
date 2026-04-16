from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

from src.config import OUTPUTS_DIR, TOPIC_PROMPTS, TOPICS


DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an educational image using pretrained Stable Diffusion")
    parser.add_argument("--topic", choices=TOPICS, default="plant_cell")
    parser.add_argument("--output", type=str, default=str(OUTPUTS_DIR / "diffusion_output.png"))
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    return parser.parse_args()


@lru_cache(maxsize=1)
def load_pipeline(model_id: str) -> StableDiffusionPipeline:
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    pipeline = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
    if use_cuda:
        pipeline = pipeline.to("cuda")
    else:
        pipeline = pipeline.to("cpu")
    pipeline.enable_attention_slicing()
    return pipeline


def generate_diffusion_image(
    topic: str,
    output_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    steps: int = 15,
) -> Path:
    prompt = TOPIC_PROMPTS.get(topic, TOPIC_PROMPTS["plant_cell"])
    pipeline = load_pipeline(model_id)
    result = pipeline(
        prompt=prompt,
        num_inference_steps=steps,
        guidance_scale=7.5,
        height=512,
        width=512,
    )
    image = result.images[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def main() -> None:
    args = parse_args()
    generate_diffusion_image(args.topic, Path(args.output), model_id=args.model_id, steps=args.steps)
    print(f"Saved diffusion image to {args.output}")


if __name__ == "__main__":
    main()
