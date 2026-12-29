
import argparse
import json
import re
import time
import threading

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm import GigaChatClient
from prompts.card_criteria import SYSTEM_PROMPT


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
THREAD_LOCAL = threading.local()


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Параллельная оценка диалогов с помощью LLM"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Путь к входному JSON",
    )

    parser.add_argument(
        "--provider",
        type=str,
        default="direct",
        choices=["direct", "aihf", "sigma", "device", "vsellm"],
    )

    parser.add_argument(
        "--model",
        type=str,
        default="GigaChat-4-708B-A41B",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=5,
    )

    return parser.parse_args()


# ============================================================
# CLIENT
# ============================================================

def get_client(args):
    """
    Создаёт отдельный экземпляр клиента для каждого потока.
    """

    if not hasattr(THREAD_LOCAL, "client"):
        THREAD_LOCAL.client = GigaChatClient(
            provider=args.provider,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    return THREAD_LOCAL.client


# ============================================================
# PROMPT
# ============================================================

def build_user_prompt(item: dict) -> str:
    """
    Формирует пользовательский запрос из диалога
    и названий критериев.

    Эталонные ответы модели не передаются.
    """

    dialogue = item["data"]["dialogue"]

    criteria = [
        criterion["name"]
        for criterion in item["golden"]["output_criteria"]
    ]

    criteria_text = "\n".join(
        f"{i}. {name}"
        for i, name in enumerate(criteria, start=1)
    )

    return f"""
Оцени следующий диалог по указанным критериям.

ДИАЛОГ:
{dialogue}

КРИТЕРИИ:
{criteria_text}
""".strip()


# ============================================================
# PROCESSING
# ============================================================

def process_item(index: int, item: dict, args) -> dict:
    """
    Обрабатывает одну запись.
    """

    user_prompt = build_user_prompt(item)

    for attempt in range(1, args.retries + 1):
        try:
            client = get_client(args)

            response = client.invoke(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            return {
                "index": index,
                "filename": item.get("filename"),
                "model_response": response,
                "status": "success",
                "error": None,
            }

        except Exception as exc:
            if attempt == args.retries:
                return {
                    "index": index,
                    "filename": item.get("filename"),
                    "model_response": None,
                    "status": "error",
                    "error": str(exc),
                }

            time.sleep(1)

    return {}


# ============================================================
# OUTPUT
# ============================================================

def get_output_path(args) -> Path:
    """
    Формирует путь:
    results/{model}/result_{pool}.json
    """

    match = re.search(r"golden_(\d+)\.json$", args.input.name)

    if not match:
        raise ValueError(
            "Не удалось определить номер пула из имени файла. "
            "Ожидается формат golden_N.json"
        )

    pool = match.group(1)

    model_name = re.sub(
        r"[^a-zA-Z0-9_.-]",
        "_",
        args.model,
    )

    output_dir = PROJECT_ROOT / "results" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir / f"result_{pool}.json"


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    input_path = args.input
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    with open(input_path, "r", encoding="utf-8") as file:
        input_data = json.load(file)

    output_path = get_output_path(args)

    print("=" * 60)
    print(f"Модель:       {args.model}")
    print(f"Провайдер:    {args.provider}")
    print(f"Входной файл: {input_path}")
    print(f"Потоки:       {args.workers}")
    print(f"Записей:      {len(input_data)}")
    print(f"Результат:    {output_path}")
    print("=" * 60)

    results = [None] * len(input_data)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:

        futures = {
            executor.submit(process_item, index, item, args): index
            for index, item in enumerate(input_data)
        }

        completed = 0

        for future in as_completed(futures):
            index = futures[future]

            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "index": index,
                    "filename": input_data[index].get("filename"),
                    "model_response": None,
                    "status": "error",
                    "error": str(exc),
                }

            results[index] = result
            completed += 1

            status = result["status"]
            print(
                f"[{completed}/{len(input_data)}] "
                f"{result['filename']} — {status}"
            )

    # Сохраняем вместе с исходными данными и golden.
    output_data = []

    for item, result in zip(input_data, results):
        output_data.append({
            **item,
            "prediction": result,
        })

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    success = sum(r["status"] == "success" for r in results)
    errors = len(results) - success

    print("\n" + "=" * 60)
    print("ОБРАБОТКА ЗАВЕРШЕНА")
    print(f"Успешно: {success}")
    print(f"Ошибок:  {errors}")
    print(f"Результат: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()


# python main.py \
#     --input ./data/golden_1.json \
#     --provider direct \
#     --model GigaChat-4-708B-A41B \
#     --workers 10 \
#     --temperature 0.1 \
#     --top-p 1.0 \
#     --retries 5