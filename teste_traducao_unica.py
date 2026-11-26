import argparse
import asyncio
import fcntl
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_from_disk
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
SPLIT = "validation"
DATASET_DIR = ROOT / "dataset_download" / "tinystories" / SPLIT
OUTPUT_DIR = ROOT / "dataset_traduzido" / SPLIT
SERVER_URL = "http://127.0.0.1:8022"
MODEL = "hy-mt3"
CONCURRENCY = 32
CHECKPOINT_SIZE = 32
PROMPT = (
    "Translate the following text into Brazilian Portuguese. Note that you should "
    "only output the translated result without any additional explanation:\n\n"
)


def save_checkpoint(rows, progress):
    if not rows:
        return

    path = OUTPUT_DIR / f"part-{uuid4().hex}.parquet"
    temporary = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), temporary)
    temporary.replace(path)
    count = len(rows)
    rows.clear()
    progress.update(count)


async def translate(client, story_id, text):
    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT + text}],
            "max_tokens": 4096,
        },
    )
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    translation = choice["message"].get("content")
    finish_reason = choice["finish_reason"]
    if finish_reason != "stop" or not isinstance(translation, str) or not translation.strip():
        raise ValueError(f"Tradução vazia ou incompleta (finish_reason={finish_reason})")

    return {
        "id": story_id,
        "split": SPLIT,
        "text_en": text,
        "text_pt_br": translation.strip(),
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "completion_tokens": body["usage"]["completion_tokens"],
    }


async def worker(client, pending, rows, errors, progress):
    for story_id, story in pending:
        try:
            result = await translate(client, story_id, story["text"])
        except (httpx.HTTPStatusError, httpx.ReadTimeout, ValueError, KeyError, IndexError, TypeError) as exc:
            errors.append((story_id, str(exc)))
            progress.set_postfix(erros=len(errors), refresh=False)
            continue

        rows.append(result)
        if len(rows) >= CHECKPOINT_SIZE:
            save_checkpoint(rows, progress)


async def run(dataset, completed, duration):
    pending = (
        (story_id, story)
        for index, story in enumerate(dataset)
        if (story_id := f"{SPLIT}:{index:08d}") not in completed
    )
    rows = []
    errors = []
    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    timeout = httpx.Timeout(60.0, connect=5.0)
    async with httpx.AsyncClient(base_url=SERVER_URL, limits=limits, timeout=timeout, trust_env=False) as client:
        health = await client.get("/health", timeout=5.0)
        health.raise_for_status()

        with tqdm(total=len(dataset), initial=len(completed), desc=SPLIT, unit="história") as progress:
            started_at = monotonic()
            workers = [asyncio.create_task(worker(client, pending, rows, errors, progress)) for _ in range(CONCURRENCY)]
            try:
                done, _ = await asyncio.wait(workers, timeout=duration, return_when=asyncio.FIRST_EXCEPTION)
                for task in done:
                    task.result()
            finally:
                for task in workers:
                    task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                save_checkpoint(rows, progress)

    elapsed = monotonic() - started_at
    print(
        f"Novas traduções: {progress.n - len(completed)} | Salvas: {progress.n}/{progress.total} "
        f"| Erros: {len(errors)} | Tempo: {elapsed:.1f}s"
    )
    if errors:
        story_id, message = errors[0]
        print(f"Primeira falha ({story_id}): {message}")


def main():
    parser = argparse.ArgumentParser(description="Traduz a validação do TinyStories por tempo limitado.")
    parser.add_argument("--minutos", type=float, default=2)
    args = parser.parse_args()
    if not 0 < args.minutos < float("inf"):
        parser.error("--minutos deve ser um número positivo e finito")

    dataset = load_from_disk(str(DATASET_DIR))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Já existe uma execução usando este diretório de saída.") from None

        completed = set()
        for path in OUTPUT_DIR.glob("part-*.parquet"):
            completed.update(pq.read_table(path, columns=["id"])["id"].to_pylist())

        if len(completed) == len(dataset):
            print(f"Validação concluída: {len(completed)} histórias salvas.")
            return

        try:
            asyncio.run(run(dataset, completed, args.minutos * 60))
        except KeyboardInterrupt:
            print("Execução interrompida. As traduções concluídas foram salvas.")
        except httpx.HTTPError as exc:
            raise SystemExit(f"Erro na comunicação com o servidor: {exc}") from exc


if __name__ == "__main__":
    main()
