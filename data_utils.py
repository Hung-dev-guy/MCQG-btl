"""Input normalization and deterministic subject/context splits (no GPU required)."""
import hashlib
import json
import random
import unicodedata
from collections import Counter

FILES = {"csdl": "dpo_csdl_v1.json", "hdh": "dpo_hdh_v1.json", "mmt": "dpo_mmt_v1.json"}
MCQ_FIELDS = {"stem", "correct_answer", "distractor_1", "distractor_2", "distractor_3"}

def context_key(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())

def normalize_mcq(value):
    obj = json.loads(value) if isinstance(value, str) else dict(value)
    if "question" in obj:
        if "stem" in obj and obj["stem"] != obj["question"]:
            raise ValueError("question và stem không khớp")
        obj["stem"] = obj.pop("question")
    if set(obj) != MCQ_FIELDS or not all(isinstance(v, str) and v.strip() for v in obj.values()):
        raise ValueError("MCQ phải có đủ 5 field dạng chuỗi không rỗng")
    return json.dumps(obj, ensure_ascii=False)

def prepare_splits(dataset_dir, experiment, seed=3407):
    if experiment not in ("Experiment01", "Experiment02"):
        raise ValueError(experiment)
    rows, invalid, hashes = [], [], {}
    for subject, filename in FILES.items():
        path = dataset_dir / filename
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError(f"{filename}: cần JSON array")
        for index, item in enumerate(data):
            try:
                context = item["context"].strip()
                if not context:
                    raise ValueError("context rỗng")
                row = {"subject": subject, "source_file": filename, "source_index": index,
                       "context": context, "context_id": hashlib.sha256(context_key(context).encode()).hexdigest(),
                       "chosen": normalize_mcq(item["chosen"]), "rejected": normalize_mcq(item["rejected"])}
                rows.append(row)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                invalid.append({"subject": subject, "source_file": filename, "source_index": index, "error": str(exc)})
    # Identical normalized contexts across subjects require manual provenance review.
    owners = {}
    for row in rows:
        owners.setdefault(row["context_id"], set()).add(row["subject"])
    if any(len(subjects) > 1 for subjects in owners.values()):
        raise ValueError("Context trùng giữa các môn: xử lý nguồn trước khi chia")
    splits = {"train": [], "val": [], "test": []}
    for subject in FILES:
        subject_rows = [r for r in rows if r["subject"] == subject]
        groups = sorted({r["context_id"] for r in subject_rows})
        random.Random(f"{seed}:{subject}").shuffle(groups)
        if len(groups) < 10:
            raise ValueError(f"{subject}: quá ít context")
        if experiment == "Experiment02" and subject == "mmt":
            assignment = {g: "test" for g in groups}
        else:
            n_test = round(len(groups) * .2) if experiment == "Experiment01" else 0
            n_val = max(1, round(len(groups) * .1))
            assignment = {g: ("test" if i < n_test else "val" if i < n_test + n_val else "train")
                          for i, g in enumerate(groups)}
        for row in subject_rows:
            splits[assignment[row["context_id"]]].append(row)
    for name, values in splits.items():
        random.Random(f"{seed}:{name}").shuffle(values)
    ids = {name: {r["context_id"] for r in values} for name, values in splits.items()}
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])
    assert sum(map(len, splits.values())) == len(rows)
    assert all(splits.values())
    if experiment == "Experiment02":
        assert all(r["subject"] != "mmt" for s in ("train", "val") for r in splits[s])
        assert all(r["subject"] == "mmt" for r in splits["test"])
    report = {"experiment": experiment, "seed": seed, "source_sha256": hashes,
              "invalid_rows": invalid, "valid_rows": len(rows),
              "unique_contexts": len(owners),
              "counts": {s: dict(Counter(r["subject"] for r in values)) for s, values in splits.items()},
              "unique_context_counts": {s: len(values) for s, values in ids.items()}}
    return splits, report

def save_splits(run_dir, splits, report):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "data_splits.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        report_path = run_dir / "data_report.json"
        existing_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
        if existing != splits or existing_report != report:
            raise FileExistsError("Dữ liệu/config đã đổi. Đặt RUN_DIR mới để giữ phép chia cũ.")
    else:
        if any(run_dir.iterdir()):
            raise FileExistsError("RUN_DIR có dữ liệu nhưng chưa có split. Dùng thư mục mới.")
        path.write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
