import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "tencent/Hy-MT3-1.8B-GGUF"
DEFAULT_FILE = "Hy-MT3-1.8B-Q8_0.gguf"
DEFAULT_MODELS_DIR = ROOT / "models"


def main():
    parser = argparse.ArgumentParser(description="Baixa o modelo Hy-MT3 GGUF do Hugging Face.")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--arquivo", default=DEFAULT_FILE)
    parser.add_argument("--pasta-destino", type=Path, default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()

    target = args.pasta_destino / args.arquivo
    if target.exists():
        print(f"O modelo já existe em {target}")
        return

    args.pasta_destino.mkdir(parents=True, exist_ok=True)
    saved_path = hf_hub_download(
        repo_id=args.repo,
        filename=args.arquivo,
        local_dir=args.pasta_destino,
    )
    print(f"Modelo salvo em {Path(saved_path).resolve()}")


if __name__ == "__main__":
    main()
