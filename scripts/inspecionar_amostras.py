import argparse
from pathlib import Path
from random import sample

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "translated"


def main():
    parser = argparse.ArgumentParser(description="Exibe amostras traduzidas do TinyStories.")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--quantidade", type=int, default=3)
    parser.add_argument("--dir", dest="output_dir", type=Path, default=None)
    args = parser.parse_args()
    if args.quantidade < 1:
        parser.error("--quantidade deve ser maior que zero")

    output_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / args.split)
    files = sorted(output_dir.glob("part-*.parquet"))
    if not files:
        raise SystemExit(f"Nenhum Parquet encontrado em {output_dir}")

    table = pq.read_table([str(path) for path in files], columns=["id", "text_en", "text_pt_br"])
    count = min(args.quantidade, table.num_rows)
    indices = sample(range(table.num_rows), count)
    for row in table.take(indices).to_pylist():
        print(f"ID: {row['id']}")
        print(f"\nInglês\n{row['text_en']}")
        print(f"\nPortuguês brasileiro\n{row['text_pt_br']}\n")


if __name__ == "__main__":
    main()
