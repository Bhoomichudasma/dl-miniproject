from __future__ import annotations

import argparse
import sys
from pathlib import Path

from icrawler.builtin.google import GoogleImageCrawler, GoogleParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASET_DIR, TOPIC_QUERIES, TOPICS
from src.data_utils import count_images, generate_synthetic_dataset


class SafeGoogleParser(GoogleParser):
    def parse(self, response):
        return super().parse(response) or []


class SafeGoogleImageCrawler(GoogleImageCrawler):
    def __init__(self, *args, **kwargs):
        super().__init__(parser_cls=SafeGoogleParser, *args, **kwargs)


def parse_int(value: str) -> int:
    cleaned_value = value.strip().rstrip(".,;")
    try:
        return int(cleaned_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download educational images using Google Image crawl")
    parser.add_argument("--topic", choices=TOPICS, required=True, help="Topic to crawl")
    parser.add_argument("--limit", type=parse_int, default=80, help="Number of images to download")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topic_dir = DATASET_DIR / args.topic
    topic_dir.mkdir(parents=True, exist_ok=True)

    query = TOPIC_QUERIES[args.topic]
    crawler = SafeGoogleImageCrawler(storage={"root_dir": str(topic_dir)})
    crawler.crawl(keyword=query, max_num=args.limit)

    saved_images = count_images(topic_dir)
    if saved_images == 0:
        saved_images = generate_synthetic_dataset(topic_dir, args.topic, count=args.limit)
        print(f"Google crawl returned no usable images, so a synthetic dataset was created for {args.topic}.")

    print(f"Saved {saved_images} images for {args.topic} in {topic_dir}")


if __name__ == "__main__":
    main()
