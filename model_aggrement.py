import json
import re
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = PROJECT_ROOT / "metrics" / "model_agreement"

MODELS = {
    "DeepSeek-V4.1-Flash": RESULTS_DIR / "DeepSeek-V4.1-Flash" / "result_1.json",
    "GigaChat-4-708B-A41B": RESULTS_DIR / "GigaChat-4-708B-A41B" / "result_1.json",
    "Qwen3.5-397b": RESULTS_DIR / "Qwen3.5-397b" / "result_1.json",
}

CRITERION_ALIASES = {
    "Сотрудник озвучил клиенту, что что для сохранения/назначения привилегий пакета услуг СберПремьер необходимо выполнять критерии":
        "Сотрудник озвучил клиенту условия сохранения/назначения привилегий пакета услуг СберПремьер",
}


def _base_normalize(name):
    if not isinstance(name, str):
        return None
    name = " ".join(name.split())
    name = name.replace("ё", "е").replace("Ё", "Е")
    return re.sub(r"^\d+\s*[.)\-–—:]\s*", "", name)


def normalize_criterion_name(name):
    normalized = _base_normalize(name)
    if normalized is None:
        return None
    aliases = {_base_normalize(k): _base_normalize(v)
               for k, v in CRITERION_ALIASES.items()}
    return aliases.get(normalized, normalized)


def normalize_answer(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str) and value.strip() in ("0", "1"):
        return int(value.strip())
    return None


def extract_json(response):
    if not isinstance(response, str) or not response.strip():
        raise ValueError("Пустой model_response")
    response = response.strip()
    response = re.sub(r"^```(?:json)?\s*", "", response, flags=re.I)
    response = re.sub(r"\s*```$", "", response)
    start = response.find("{")
    if start < 0:
        raise ValueError("В model_response не найден JSON")
    data, _ = json.JSONDecoder().raw_decode(response[start:])
    if not isinstance(data, dict):
        raise ValueError("Ожидался JSON-объект")
    return data


def get_filename(item):
    filename = item.get("filename")
    if not filename and isinstance(item.get("prediction"), dict):
        filename = item["prediction"].get("filename")
    return filename


def extract_prediction_map(item):
    diagnostics = {
        "invalid_response": None,
        "invalid_criteria_items": [],
        "invalid_answers": [],
        "duplicate_criteria": [],
    }
    prediction = item.get("prediction") or {}
    if not isinstance(prediction, dict):
        diagnostics["invalid_response"] = "prediction не является объектом"
        return None, diagnostics
    try:
        prediction_json = extract_json(prediction.get("model_response"))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        diagnostics["invalid_response"] = str(exc)
        return None, diagnostics

    raw_criteria = prediction_json.get("criteria")
    if not isinstance(raw_criteria, list):
        diagnostics["invalid_response"] = "Отсутствует список criteria"
        return None, diagnostics

    criteria_map = {}
    for index, criterion in enumerate(raw_criteria):
        if not isinstance(criterion, dict):
            diagnostics["invalid_criteria_items"].append({"index": index, "value": criterion})
            continue
        raw_name = criterion.get("name")
        name = normalize_criterion_name(raw_name)
        if not name or name.lower() == "fork":
            continue
        answer = normalize_answer(criterion.get("answer"))
        if answer is None:
            diagnostics["invalid_answers"].append({
                "index": index, "name": raw_name,
                "normalized_name": name, "answer": criterion.get("answer")
            })
            continue
        if name in criteria_map:
            diagnostics["duplicate_criteria"].append({
                "name": raw_name, "normalized_name": name
            })
        criteria_map[name] = answer
    return criteria_map, diagnostics


def load_model_results(model_name, path):
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл {model_name}: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Ожидался список записей в {path}")

    records, duplicates = {}, []
    diag = {
        "total_records": len(data), "records_without_filename": 0,
        "invalid_responses": 0, "invalid_criteria_items": 0,
        "invalid_answers": 0, "duplicate_criteria": 0,
    }
    for row_index, item in enumerate(data):
        if not isinstance(item, dict):
            diag["records_without_filename"] += 1
            continue
        filename = get_filename(item)
        if not filename:
            diag["records_without_filename"] += 1
            continue
        criteria, d = extract_prediction_map(item)
        diag["invalid_responses"] += d["invalid_response"] is not None
        diag["invalid_criteria_items"] += len(d["invalid_criteria_items"])
        diag["invalid_answers"] += len(d["invalid_answers"])
        diag["duplicate_criteria"] += len(d["duplicate_criteria"])
        if filename in records:
            duplicates.append(filename)
        records[filename] = {"criteria": criteria, "diagnostics": d, "row_index": row_index}
    diag["unique_filenames"] = len(records)
    diag["duplicate_filenames"] = len(duplicates)
    return records, diag, duplicates


def compare_two_models(left_map, right_map):
    left_map, right_map = left_map or {}, right_map or {}
    left_names, right_names = set(left_map), set(right_map)
    all_names = left_names | right_names
    disagreements = []
    agreements = 0
    for name in sorted(all_names):
        left_answer, right_answer = left_map.get(name), right_map.get(name)
        if left_answer is not None and left_answer == right_answer:
            agreements += 1
        else:
            reason = ("missing_in_left" if left_answer is None else
                      "missing_in_right" if right_answer is None else "different_answers")
            disagreements.append({
                "criterion": name, "left_answer": left_answer,
                "right_answer": right_answer, "reason": reason,
            })
    common = left_names & right_names
    common_agreements = sum(left_map[n] == right_map[n] for n in common)
    total = len(all_names)
    return {
        "total_criteria": total,
        "agreements": agreements,
        "disagreements": len(disagreements),
        "criterion_agreement": round(agreements / total, 5) if total else None,
        "common_criteria": len(common),
        "common_criteria_agreements": common_agreements,
        "common_criteria_agreement": round(common_agreements / len(common), 5) if common else None,
        "missing_in_left": len(right_names - left_names),
        "missing_in_right": len(left_names - right_names),
        "dialogue_exact_agreement": left_map == right_map,
        "disagreement_details": disagreements,
    }


def summarize_pair(results):
    total = sum(x["total_criteria"] for x in results)
    agreements = sum(x["agreements"] for x in results)
    common = sum(x["common_criteria"] for x in results)
    common_agreements = sum(x["common_criteria_agreements"] for x in results)
    dialogues = len(results)
    exact = sum(x["dialogue_exact_agreement"] for x in results)
    return {
        "dialogues_compared": dialogues,
        "dialogue_exact_agreements": exact,
        "dialogue_exact_agreement": round(exact / dialogues, 5) if dialogues else None,
        "criteria_compared": total,
        "criterion_agreements": agreements,
        "criterion_agreement": round(agreements / total, 5) if total else None,
        "common_criteria_compared": common,
        "common_criteria_agreements": common_agreements,
        "common_criteria_agreement": round(common_agreements / common, 5) if common else None,
    }


def compare_all_three(model_records, model_names):
    common_files = set.intersection(*(set(model_records[n]) for n in model_names))
    per_dialogue = []
    total_criteria = unanimous_criteria = unanimous_dialogues = 0
    for filename in sorted(common_files):
        maps = {n: model_records[n][filename]["criteria"] or {} for n in model_names}
        all_names = set().union(*(set(m) for m in maps.values()))
        disagreements = []
        dialogue_unanimous = True
        dialogue_unanimous_count = 0
        for criterion in sorted(all_names):
            answers = {n: maps[n].get(criterion) for n in model_names}
            values = list(answers.values())
            is_unanimous = all(v is not None for v in values) and len(set(values)) == 1
            total_criteria += 1
            if is_unanimous:
                unanimous_criteria += 1
                dialogue_unanimous_count += 1
            else:
                dialogue_unanimous = False
                disagreements.append({"criterion": criterion, "answers": answers})
        if dialogue_unanimous:
            unanimous_dialogues += 1
        per_dialogue.append({
            "filename": filename,
            "dialogue_unanimous": dialogue_unanimous,
            "criteria_compared": len(all_names),
            "unanimous_criteria": dialogue_unanimous_count,
            "disagreements": disagreements,
        })
    total_dialogues = len(common_files)
    return {
        "dialogues_compared": total_dialogues,
        "unanimous_dialogues": unanimous_dialogues,
        "dialogue_unanimous_agreement": round(unanimous_dialogues / total_dialogues, 5) if total_dialogues else None,
        "criteria_compared": total_criteria,
        "unanimous_criteria": unanimous_criteria,
        "criterion_unanimous_agreement": round(unanimous_criteria / total_criteria, 5) if total_criteria else None,
        "per_dialogue": per_dialogue,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_records, model_diagnostics, duplicate_filenames = {}, {}, {}
    for model_name, path in MODELS.items():
        print(f"Загрузка {model_name}: {path}")
        records, diag, duplicates = load_model_results(model_name, path)
        model_records[model_name] = records
        model_diagnostics[model_name] = diag
        duplicate_filenames[model_name] = duplicates
        print(f"  Уникальных диалогов: {len(records)}, невалидных ответов: {diag['invalid_responses']}")

    model_names = list(MODELS)
    pairwise = {}
    for left_name, right_name in combinations(model_names, 2):
        left, right = model_records[left_name], model_records[right_name]
        common_files = sorted(set(left) & set(right))
        per_dialogue = []
        for filename in common_files:
            result = compare_two_models(left[filename]["criteria"], right[filename]["criteria"])
            per_dialogue.append({"filename": filename, **result})
        key = f"{left_name}__vs__{right_name}"
        pairwise[key] = {
            "models": [left_name, right_name],
            "files_left": len(left), "files_right": len(right),
            "common_files": len(common_files),
            "only_in_left": sorted(set(left) - set(right)),
            "only_in_right": sorted(set(right) - set(left)),
            "summary": summarize_pair(per_dialogue),
            "per_dialogue": per_dialogue,
        }

    three_way = compare_all_three(model_records, model_names)
    output = {
        "models": model_diagnostics,
        "duplicate_filenames": duplicate_filenames,
        "pairwise": pairwise,
        "three_way": three_way,
        "normalization": {
            "whitespace": True, "yo_to_e": True, "leading_numbering": True,
            "criterion_aliases": CRITERION_ALIASES,
            "fork_excluded": True,
            "missing_criterion_counts_as_disagreement": True,
        },
    }
    output_path = OUTPUT_DIR / "agreement.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\nПОПАРНАЯ СОГЛАСОВАННОСТЬ")
    for key, result in pairwise.items():
        s = result["summary"]
        print(f"\n{key}")
        print(f"Общих диалогов: {result['common_files']}")
        print(f"Criterion Agreement: {s['criterion_agreement']}")
        print(f"Dialogue Exact Agreement: {s['dialogue_exact_agreement']}")
        print(f"Agreement по общим критериям: {s['common_criteria_agreement']}")
    print("\nСОГЛАСОВАННОСТЬ ВСЕХ ТРЁХ МОДЕЛЕЙ")
    print(f"Criterion Unanimous Agreement: {three_way['criterion_unanimous_agreement']}")
    print(f"Dialogue Unanimous Agreement: {three_way['dialogue_unanimous_agreement']}")
    print(f"\nРезультаты сохранены: {output_path}")


if __name__ == "__main__":
    main()
