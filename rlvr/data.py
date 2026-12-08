"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+" and left > right:
                    left, right = right, left
                left = f"({left}{op}{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                if left > right:
                    left, right = right, left
                left = f"({left}*{right})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Unexpected end of expression")

        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return inner

        start = pos
        if ch == "-":
            pos += 1
            if pos >= n or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Unary minus must immediately precede an ASCII digit")
        elif not ("0" <= ch <= "9"):
            raise ValueError(f"Unexpected character in expression: {ch!r}")

        while pos < n and "0" <= expr[pos] <= "9":
            pos += 1

        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"Unexpected trailing character at index {pos}: {expr[pos]!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(heldout_families, (str, bytes)):
        raise ValueError("heldout_families must be an iterable of family names")
    try:
        heldout_list = list(heldout_families)
    except TypeError as exc:
        raise ValueError("heldout_families must be iterable") from exc
    if not all(_is_nonempty_str(fam) for fam in heldout_list):
        raise ValueError("All heldout_families entries must be non-empty strings")
    heldout_set = set(heldout_list)

    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared: list[tuple[str, int, str, str, str, str, dict]] = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("Each row must have non-empty string id and family")
        if not isinstance(expr, str):
            raise ValueError("expr must be a str")
        fp = expr_fingerprint(expr)

        if not isinstance(prompt, list) or not prompt:
            raise ValueError("prompt must be a non-empty list of messages")
        for msg in prompt:
            if (not isinstance(msg, dict)
                    or not isinstance(msg.get("role"), str)
                    or not isinstance(msg.get("content"), str)):
                raise ValueError("Each prompt message must be a dict with string role and content")
        ph = prompt_hash(prompt)

        if not isinstance(split, str) or split not in valid_splits:
            raise ValueError(f"Invalid split: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split == "heldout":
                raise ValueError("Non-heldout family cannot have split='heldout'")
            target_split = split

        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except TypeError as exc:
            raise ValueError("Row must be JSON-serializable") from exc

        prepared.append((row_id, split_priority[target_split], canonical_json, target_split, ph, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for row_id, _, _, target_split, ph, fp, row in prepared:
        if row_id in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ValueError("p must be a finite number in [0, 1]")
    p_val = float(p)
    if not (0.0 <= p_val <= 1.0):
        raise ValueError("p must be in [0, 1]")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate entry must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("Each passrate entry must have non-empty string id and family")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate id in passrates: {row_id!r}")
        seen_ids.add(row_id)
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError("c must be an int in [0, 8]")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError("n, if present, must be int 8")
    return passrates


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    _validate_passrates(passrates)

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Not enough eligible rows to select n IDs")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], deque()).append(row["id"])

    family_names = sorted(by_family)
    selected: list[str] = []
    while len(selected) < n:
        for family in family_names:
            queue = by_family[family]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break

    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    _validate_passrates(passrates)

    if not isinstance(ids, list):
        raise ValueError("ids must be a list")

    by_id = {row["id"]: row["c"] for row in passrates}
    seen_req: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or task_id in seen_req or task_id not in by_id:
            raise ValueError(f"Invalid, duplicate, or missing task_id: {task_id!r}")
        seen_req.add(task_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return total / len(ids)
