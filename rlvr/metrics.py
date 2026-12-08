"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, and k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_strict_int(seed):
        raise ValueError("seed must be an int")

    keys = a.keys()
    if not keys or keys != b.keys() or keys != families.keys():
        raise ValueError("a, b, and families must share the exact same non-empty ID set")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    total_delta = 0.0
    for task_id in sorted(keys):
        if not _is_nonempty_str(task_id):
            raise ValueError("All task IDs must be non-empty strings")
        val_a, val_b, fam = a[task_id], b[task_id], families[task_id]
        if not (_is_finite_num(val_a) and _is_finite_num(val_b)):
            raise ValueError("Metric values in a and b must be finite numbers")
        if not _is_nonempty_str(fam):
            raise ValueError("Family names must be non-empty strings")
        delta = float(val_a) - float(val_b)
        by_family[fam].append((task_id, delta))
        total_delta += delta

    family_deltas = [
        [delta for _, delta in sorted(by_family[fam], key=lambda item: item[0])]
        for fam in sorted(by_family)
    ]

    n_total = len(keys)
    point = total_delta / n_total
    rng = random.Random(seed)

    round_means: list[float] = []
    for _ in range(iters):
        sample_sum = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                sample_sum += deltas[rng.randrange(m)]
        round_means.append(sample_sum / n_total)

    round_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point), float(round_means[lo_idx]), float(round_means[hi_idx])


def _aggregate_group(task_ids: list[str], task_records: dict[str, dict], k_list: tuple[int, ...]) -> dict:
    n_tasks = len(task_ids)
    summary: dict = {}
    for k in k_list:
        summary[f"pass_at_{k}"] = sum(
            pass_at_k(task_records[tid]["n_sampled"], task_records[tid]["c_sampled"], k)
            for tid in task_ids
        ) / n_tasks

    all_rows = [row for tid in task_ids for row in task_records[tid]["rows"]]
    greedy_rows = [task_records[tid]["greedy_row"] for tid in task_ids]
    n_rows = len(all_rows)
    summary["greedy_accuracy"] = sum(row["correct"] for row in greedy_rows) / n_tasks
    summary["format_rate"] = sum(1 for row in all_rows if row["formatted"]) / n_rows
    summary["truncation_rate"] = sum(1 for row in all_rows if row["truncated"]) / n_rows
    summary["mean_length"] = sum(row["length"] for row in all_rows) / n_rows
    return summary


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (tuple, list)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of unique positive ints")
    for k in k_list:
        if not _is_strict_int(k) or k < 1:
            raise ValueError("All k values in k_list must be positive ints")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list must not contain duplicate k values")
    k_tuple = tuple(k_list)
    max_k = max(k_tuple)

    if not rows:
        return {}

    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bools")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        ckpt_map = grouped[ckpt]
        if tid not in ckpt_map:
            ckpt_map[tid] = {
                "family": fam,
                "sample_indices": set(),
                "rows": [],
                "greedy_rows": [],
                "n_sampled": 0,
                "c_sampled": 0,
            }
        rec = ckpt_map[tid]
        if rec["family"] != fam:
            raise ValueError(f"Conflicting family for ({ckpt}, {tid})")
        if sample_idx in rec["sample_indices"]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for ({ckpt}, {tid})")
        rec["sample_indices"].add(sample_idx)
        rec["rows"].append(row)
        if greedy:
            rec["greedy_rows"].append(row)
        else:
            rec["n_sampled"] += 1
            rec["c_sampled"] += correct

    result: dict = {}
    for ckpt in sorted(grouped):
        ckpt_map = grouped[ckpt]
        by_family_ids: dict[str, list[str]] = defaultdict(list)
        for tid, rec in ckpt_map.items():
            if len(rec["greedy_rows"]) != 1:
                raise ValueError(f"Expected exactly 1 greedy row for ({ckpt}, {tid})")
            if rec["n_sampled"] < 1 or rec["n_sampled"] < max_k:
                raise ValueError(f"Insufficient sampled rows for ({ckpt}, {tid})")
            rec["greedy_row"] = rec["greedy_rows"][0]
            by_family_ids[rec["family"]].append(tid)

        all_ids = sorted(ckpt_map)
        ckpt_summary = _aggregate_group(all_ids, ckpt_map, k_tuple)
        ckpt_summary["by_family"] = {
            fam: _aggregate_group(sorted(by_family_ids[fam]), ckpt_map, k_tuple)
            for fam in sorted(by_family_ids)
        }
        result[ckpt] = ckpt_summary

    return result
