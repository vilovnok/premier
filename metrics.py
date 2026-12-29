
import argparse
import json
import re

from pathlib import Path
from collections import defaultdict


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CRITERION_ALIASES = {
    "Сотрудник озвучил клиенту, что что для сохранения/назначения привилегий пакета услуг СберПремьер необходимо выполнять критерии":
        "Сотрудник озвучил клиенту условия сохранения/назначения привилегий пакета услуг СберПремьер",
}

# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Расчёт метрик качества классификации"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Путь к файлу result_N.json",
    )

    return parser.parse_args()


# ============================================================
# JSON PARSING
# ============================================================

def extract_json(response: str) -> dict:
    """
    Извлекает JSON из ответа модели.

    Поддерживает:
    - обычный JSON;
    - JSON внутри ```json ... ```;
    - JSON внутри ``` ... ```.
    """

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Пустой ответ модели")

    response = response.strip()

    # Убираем Markdown-обёртку.
    response = re.sub(
        r"^```(?:json)?\s*",
        "",
        response,
        flags=re.IGNORECASE,
    )

    response = re.sub(r"\s*```$", "", response)

    # Ищем начало JSON.
    start = response.find("{")

    if start == -1:
        raise ValueError("В ответе модели не найден JSON")

    decoder = json.JSONDecoder()
    data, _ = decoder.raw_decode(response[start:])

    if not isinstance(data, dict):
        raise ValueError("Ожидался JSON-объект")

    return data


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_answer(value):
    """
    Приводит answer к бинарному значению 0 или 1.
    """

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        if value in (0, 1):
            return int(value)

    if isinstance(value, str):
        value = value.strip()

        if value in ("0", "1"):
            return int(value)

    return None

def normalize_criterion_name(name):
    if not isinstance(name, str):
        return None

    normalized = " ".join(name.split())
    normalized = normalized.replace("ё", "е").replace("Ё", "Е")

    return CRITERION_ALIASES.get(normalized, normalized)

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(tp, fp, tn, fn):
    total = tp + fp + tn + fn

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    accuracy = (
        (tp + tn) / total
        if total > 0 else 0.0
    )

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "accuracy": round(accuracy, 5),
    }


def create_counter():
    return {
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
    }


def update_counter(counter, golden, prediction):
    if golden == 1 and prediction == 1:
        counter["tp"] += 1

    elif golden == 0 and prediction == 1:
        counter["fp"] += 1

    elif golden == 0 and prediction == 0:
        counter["tn"] += 1

    elif golden == 1 and prediction == 0:
        counter["fn"] += 1

def is_valid_criterion(name):
    """
    Проверяет, является ли элемент полноценным критерием.
    fork исключается из классификации.
    """
    normalized_name = normalize_criterion_name(name)

    return (
        normalized_name is not None
        and normalized_name.lower() != "fork"
    )

# ============================================================
# PROCESSING
# ============================================================

def process_results(input_data):
    """
    Сопоставляет golden и prediction по названию критерия.

    overall:
        Доля диалогов, в которых совпали все критерии.

    micro_average:
        Метрики по всем отдельным сравнениям критериев.

    macro_average:
        Средние метрики по отдельным критериям.
    """

    criterion_counters = defaultdict(create_counter)

    processed = 0
    invalid_responses = 0
    missing_predictions = 0
    missing_criteria = 0
    invalid_answers = 0

    # Для overall.
    exact_matches = 0

    for item in input_data:

        golden = item.get("golden") or {}
        prediction = item.get("prediction") or {}

        golden_criteria = [
            criterion
            for criterion in (golden.get("output_criteria") or [])
            if isinstance(criterion, dict)
            and is_valid_criterion(criterion.get("name"))
        ]

        # По умолчанию диалог не считается полностью совпавшим.
        dialogue_exact_match = True

        # Извлекаем ответ модели.
        try:
            prediction_json = extract_json(
                prediction.get("model_response")
            )

            prediction_criteria = prediction_json.get("criteria")

            if not isinstance(prediction_criteria, list):
                raise ValueError(
                    "В ответе модели отсутствует список criteria"
                )

        except (ValueError, TypeError, json.JSONDecodeError):
            invalid_responses += 1
            continue

        processed += 1

        # Пустой список критериев не считается полным совпадением.
        if not golden_criteria:
            dialogue_exact_match = False

        # Индексируем предсказания по названию критерия.
        prediction_map = {}
        duplicate_predictions = set()

        for criterion in prediction_criteria:

            if not isinstance(criterion, dict):
                dialogue_exact_match = False
                continue

            name = criterion.get("name")

            if not is_valid_criterion(name):
                continue

            name = normalize_criterion_name(name)

            if name in prediction_map:
                duplicate_predictions.add(name)

            prediction_map[name] = criterion

        # Проверяем дополнительные критерии в ответе модели.

        golden_names = {
            normalize_criterion_name(c.get("name"))
            for c in golden_criteria
            if isinstance(c, dict)
            and isinstance(c.get("name"), str)
        }

        for name in prediction_map:
            if name not in golden_names:
                missing_criteria += 1
                dialogue_exact_match = False

        # Дублирующиеся критерии также означают несовпадение.
        if duplicate_predictions:
            dialogue_exact_match = False

        # Сравниваем каждый golden-критерий.
        for golden_criterion in golden_criteria:

            if not isinstance(golden_criterion, dict):
                dialogue_exact_match = False
                continue

            name = golden_criterion.get("name")

            if not isinstance(name, str):
                dialogue_exact_match = False
                continue

            name = normalize_criterion_name(name)

            if name not in prediction_map:
                missing_predictions += 1
                dialogue_exact_match = False
                continue

            predicted_criterion = prediction_map[name]

            golden_answer = normalize_answer(
                golden_criterion.get("answer")
            )

            predicted_answer = normalize_answer(
                predicted_criterion.get("answer")
            )

            if golden_answer is None or predicted_answer is None:
                invalid_answers += 1
                dialogue_exact_match = False
                continue

            # Сравнение для overall.
            if golden_answer != predicted_answer:
                dialogue_exact_match = False

            # Счётчики для метрик отдельных критериев.
            update_counter(
                criterion_counters[name],
                golden_answer,
                predicted_answer,
            )

        # Полное совпадение всех критериев диалога.
        if dialogue_exact_match:
            exact_matches += 1

    # ========================================================
    # OVERALL — EXACT MATCH ACCURACY
    # ========================================================

    total_dialogues = len(input_data)

    overall = {
        "total_dialogues": total_dialogues,
        "exact_matches": exact_matches,
        "exact_match_accuracy": round(
            exact_matches / total_dialogues,
            5,
        ) if total_dialogues > 0 else 0.0,
    }

    # ========================================================
    # METRICS BY CRITERION
    # ========================================================

    criteria_metrics = {}

    for name, counter in criterion_counters.items():
        criteria_metrics[name] = calculate_metrics(**counter)

    # ========================================================
    # MICRO AVERAGE
    # ========================================================

    total_counter = create_counter()

    for counter in criterion_counters.values():
        for key in total_counter:
            total_counter[key] += counter[key]

    micro = calculate_metrics(**total_counter)

    # ========================================================
    # MACRO AVERAGE
    # ========================================================

    valid_criteria = [
        metrics
        for metrics in criteria_metrics.values()
        if metrics["total"] > 0
    ]

    macro = {}

    for metric in ("precision", "recall", "f1", "accuracy"):
        macro[metric] = round(
            sum(m[metric] for m in valid_criteria)
            / len(valid_criteria),
            5,
        ) if valid_criteria else 0.0

    return {
        "summary": {
            "total_dialogues": total_dialogues,
            "processed_dialogues": processed,
            "invalid_responses": invalid_responses,
            "missing_predictions": missing_predictions,
            "missing_criteria": missing_criteria,
            "invalid_answers": invalid_answers,
            "criteria_count": len(criteria_metrics),
        },
        "overall": overall,
        "micro_average": micro,
        "macro_average": macro,
        "criteria": criteria_metrics,
    }

# ============================================================
# OUTPUT
# ============================================================

def get_output_path(input_path: Path):
    """
    Формирует путь:
    metrics/{model}/metrics.json
    """

    match = re.fullmatch(
        r"result_(\d+)\.json",
        input_path.name,
    )

    if not match:
        raise ValueError(
            "Ожидается имя входного файла result_N.json"
        )

    pool = match.group(1)
    model_name = input_path.parent.name

    output_dir = PROJECT_ROOT / "metrics" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir / "metrics.json", pool, model_name


def save_metrics(output_path, pool, model_name, metrics):
    """
    Сохраняет метрики конкретного пула.

    Если metrics.json уже существует, остальные пулы сохраняются.
    """

    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as file:
            output_data = json.load(file)
    else:
        output_data = {
            "model": model_name,
            "pools": {},
        }

    output_data["pools"][pool] = metrics

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            ensure_ascii=False,
            indent=4,
        )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Расчёт метрик качества классификации"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Директория модели с файлами result_N.json",
    )

    args = parser.parse_args()

    input_dir = args.input.resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Директория не найдена: {input_dir}")

    model_name = input_dir.name

    result_files = sorted(
        input_dir.glob("result_*.json"),
        key=lambda path: int(
            re.search(r"result_(\d+)\.json$", path.name).group(1)
        ) if re.search(r"result_(\d+)\.json$", path.name) else float("inf"),
    )

    if not result_files:
        raise ValueError(
            f"В директории {input_dir} не найдены файлы result_N.json"
        )

    metrics_dir = PROJECT_ROOT / "metrics" / model_name
    metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = metrics_dir / "metrics.json"

    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as file:
            metrics_data = json.load(file)
    else:
        metrics_data = {
            "model": model_name,
            "pools": {},
        }

    print(f"Модель: {model_name}")
    print(f"Найдено пулов: {len(result_files)}")

    for input_path in result_files:
        match = re.search(r"result_(\d+)\.json$", input_path.name)

        if not match:
            continue

        pool = match.group(1)

        print(f"\nОбработка пула {pool}: {input_path.name}")

        with input_path.open("r", encoding="utf-8") as file:
            results = json.load(file)

        pool_metrics = process_results(results)

        metrics_data["pools"][pool] = pool_metrics

        print(
            f"Обработано диалогов: "
            f"{pool_metrics['summary']['processed_dialogues']}"
        )

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics_data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nМетрики сохранены: {metrics_path}")


if __name__ == "__main__":
    main()


# python metrics.py --input ./results/GigaChat-4-708B-A41B
