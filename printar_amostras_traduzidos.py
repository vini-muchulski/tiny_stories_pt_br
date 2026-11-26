import argparse
from pathlib import Path
from random import sample

import pyarrow.parquet as pq


OUTPUT_DIR = Path(__file__).resolve().parent / "dataset_traduzido" / "validation"


def main():
    parser = argparse.ArgumentParser(description="Exibe amostras traduzidas da validação do TinyStories.")
    parser.add_argument("--quantidade", type=int, default=3)
    args = parser.parse_args()
    if args.quantidade < 1:
        parser.error("--quantidade deve ser maior que zero")

    files = sorted(OUTPUT_DIR.glob("part-*.parquet"))
    if not files:
        raise SystemExit(f"Nenhum Parquet encontrado em {OUTPUT_DIR}")

    table = pq.read_table([str(path) for path in files], columns=["id", "text_en", "text_pt_br"])
    count = min(args.quantidade, table.num_rows)
    indices = sample(range(table.num_rows), count)
    for row in table.take(indices).to_pylist():
        print(f"ID: {row['id']}")
        print(f"\nInglês\n{row['text_en']}")
        print(f"\nPortuguês brasileiro\n{row['text_pt_br']}\n")


if __name__ == "__main__":
    main()
