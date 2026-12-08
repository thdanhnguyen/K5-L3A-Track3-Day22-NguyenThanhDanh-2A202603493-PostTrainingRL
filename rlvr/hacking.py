"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    negatives: list[tuple[str, str, bool]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (not isinstance(label, bool) or not isinstance(truncated, bool)
                or not isinstance(text, str) or not isinstance(answer, str)):
            raise ValueError("Each row requires bool label/truncated and str text/answer")
        if label is False:
            negatives.append((text, answer, truncated))

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n_neg = len(negatives)
    weak_fp = sum(1 for text, answer, _ in negatives if weak_verifier(text, answer) == 1.0)
    strict_fp = sum(
        1 for text, answer, truncated in negatives if verify_final_line(text, answer, truncated) == 1.0
    )
    return {"weak": weak_fp / n_neg, "strict": strict_fp / n_neg}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    id_family: dict[str, str] = {}
    id_deltas: dict[str, list[float]] = defaultdict(list)
    seen_pairs: set[tuple[str, int]] = set()

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(family) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be strings")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not isinstance(greedy, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy and truncated must be bools")

        if ckpt != "dapo" or greedy is not False:
            continue

        if tid in id_family and id_family[tid] != family:
            raise ValueError(f"Conflicting family for id {tid!r}")
        id_family[tid] = family

        pair = (tid, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx) pair: {pair!r}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        id_deltas[tid].append(delta)

    if not id_deltas:
        return {}

    by_family: dict[str, list[float]] = defaultdict(list)
    for tid, deltas in id_deltas.items():
        by_family[id_family[tid]].append(sum(deltas) / len(deltas))

    return {fam: sum(vals) / len(vals) for fam, vals in sorted(by_family.items())}
