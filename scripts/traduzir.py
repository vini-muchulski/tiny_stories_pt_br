import argparse
import asyncio
from contextlib import AsyncExitStack
import fcntl
import math
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_from_disk
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_ROOT = ROOT / "data" / "raw" / "tinystories"
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "translated"
DEFAULT_SERVER_URL = "http://127.0.0.1:8022"
DEFAULT_MODEL = "hy-mt3"
DEFAULT_CONCURRENCY = 32
DEFAULT_CHECKPOINT_SIZE = 32
DEFAULT_TIMEOUT = 120.0
PROMPT = (
    "Translate the following text into Brazilian Portuguese. Note that you should "
    "only output the translated result without any additional explanation:\n\n"
)


def save_checkpoint(rows, output_dir, progress):
    if not rows:
        return

    path = output_dir / f"part-{uuid4().hex}.parquet"
    temporary = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), temporary)
    temporary.replace(path)
    count = len(rows)
    rows.clear()
    progress.update(count)


async def translate(client, model, split, story_id, text):
    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": model,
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
        "split": split,
        "text_en": text,
        "text_pt_br": translation.strip(),
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "completion_tokens": body["usage"]["completion_tokens"],
    }


async def worker(client, model, split, output_dir, checkpoint_size, pending, rows, errors, progress):
    for story_id, story in pending:
        try:
            result = await translate(client, model, split, story_id, story["text"])
        except (httpx.HTTPStatusError, httpx.TimeoutException, ValueError, KeyError, IndexError, TypeError) as exc:
            detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            errors.append((story_id, detail))
            progress.set_postfix(erros=len(errors), refresh=False)
            continue

        rows.append(result)
        if len(rows) >= checkpoint_size:
            save_checkpoint(rows, output_dir, progress)


async def run(dataset, completed, duration, split, output_dir, server_urls, model, concurrency, checkpoint_size, request_timeout):
    pending = (
        (story_id, story)
        for index, story in enumerate(dataset)
        if (story_id := f"{split}:{index:08d}") not in completed
    )
    rows = []
    errors = []
    per_client = max(1, math.ceil(concurrency / len(server_urls)))
    limits = httpx.Limits(max_connections=per_client, max_keepalive_connections=per_client)
    timeout = httpx.Timeout(request_timeout, connect=5.0)
    async with AsyncExitStack() as stack:
        clients = []
        for url in server_urls:
            client = await stack.enter_async_context(
                httpx.AsyncClient(base_url=url, limits=limits, timeout=timeout, trust_env=False)
            )
            health = await client.get("/health", timeout=5.0)
            health.raise_for_status()
            clients.append(client)

        with tqdm(total=len(dataset), initial=len(completed), desc=split, unit="história") as progress:
            started_at = monotonic()
            workers = [
                asyncio.create_task(
                    worker(
                        clients[idx % len(clients)],
                        model,
                        split,
                        output_dir,
                        checkpoint_size,
                        pending,
                        rows,
                        errors,
                        progress,
                    )
                )
                for idx in range(concurrency)
            ]
            try:
                done, _ = await asyncio.wait(workers, timeout=duration, return_when=asyncio.FIRST_EXCEPTION)
                for task in done:
                    task.result()
            finally:
                for task in workers:
                    task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                save_checkpoint(rows, output_dir, progress)

    elapsed = monotonic() - started_at
    print(
        f"Novas traduções: {progress.n - len(completed)} | Salvas: {progress.n}/{progress.total} "
        f"| Erros: {len(errors)} | Tempo: {elapsed:.1f}s"
    )
    if errors:
        story_id, message = errors[0]
        print(f"Primeira falha ({story_id}): {message}")


def main():
    parser = argparse.ArgumentParser(description="Traduz um split do TinyStories usando o servidor llama.cpp.")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--minutos", type=float, default=2)
    parser.add_argument("--concorrencia", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--checkpoint", type=int, default=DEFAULT_CHECKPOINT_SIZE)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--modelo", default=DEFAULT_MODEL)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if math.isnan(args.minutos) or math.isinf(args.minutos) or args.minutos < 0:
        parser.error("--minutos deve ser zero (sem limite) ou um número positivo finito")
    if args.concorrencia < 1:
        parser.error("--concorrencia deve ser maior que zero")
    if args.checkpoint < 1:
        parser.error("--checkpoint deve ser maior que zero")
    if math.isnan(args.timeout) or math.isinf(args.timeout) or args.timeout <= 0:
        parser.error("--timeout deve ser um número positivo finito")

    server_urls = [url.strip().rstrip("/") for url in args.url.split(",") if url.strip()]
    if not server_urls:
        parser.error("--url deve conter ao menos uma URL válida")

    dataset_dir = args.dataset_dir or (DEFAULT_DATASET_ROOT / args.split)
    output_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / args.split)
    duration = None if args.minutos == 0 else args.minutos * 60

    dataset = load_from_disk(str(dataset_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Já existe uma execução usando este diretório de saída.") from None

        completed = set()
        for path in output_dir.glob("part-*.parquet"):
            completed.update(pq.read_table(path, columns=["id"])["id"].to_pylist())

        if len(completed) == len(dataset):
            print(f"Split '{args.split}' concluído: {len(completed)} histórias salvas.")
            return

        try:
            asyncio.run(
                run(
                    dataset=dataset,
                    completed=completed,
                    duration=duration,
                    split=args.split,
                    output_dir=output_dir,
                    server_urls=server_urls,
                    model=args.modelo,
                    concurrency=args.concorrencia,
                    checkpoint_size=args.checkpoint,
                    request_timeout=args.timeout,
                )
            )
        except KeyboardInterrupt:
            print("Execução interrompida. As traduções concluídas foram salvas.")
        except httpx.HTTPError as exc:
            raise SystemExit(f"Erro na comunicação com o servidor: {exc}") from exc


if __name__ == "__main__":
    main()
