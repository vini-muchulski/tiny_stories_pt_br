import argparse
from pathlib import Path

from datasets import load_dataset


ROOT = Path(__file__).resolve().parent.parent
DATASET_NAME = "roneneldan/TinyStories"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "raw" / "tinystories"


def main():
    parser = argparse.ArgumentParser(description="Baixa o dataset TinyStories e salva em formato Apache Arrow.")
    parser.add_argument("--destino", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sobrescrever", action="store_true")
    args = parser.parse_args()

    if args.destino.exists() and not args.sobrescrever:
        print(f"O dataset já existe em {args.destino}. Use --sobrescrever para baixar novamente.")
        return

    args.destino.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET_NAME)
    dataset.save_to_disk(str(args.destino))

    print(f"Dataset salvo em {args.destino.resolve()}")
    for split, stories in dataset.items():
        print(f"{split}: {len(stories)} histórias")


if __name__ == "__main__":
    main()
