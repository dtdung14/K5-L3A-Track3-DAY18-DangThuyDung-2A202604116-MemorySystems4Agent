from __future__ import annotations

import dataclasses
import json
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    ("Agent", "agent_name"),
    ("Agent tokens only", "agent_tokens_only"),
    ("Prompt tokens processed", "prompt_tokens_processed"),
    ("Cross-session recall", "recall_score"),
    ("Response quality", "response_quality"),
    ("Memory growth (bytes)", "memory_growth_bytes"),
    ("Compactions", "compactions"),
)

# Câu trả lời thừa nhận không biết (dùng trong heuristic quality).
_UNKNOWN_MARKERS = re.compile(r"(chưa có thông tin|không biết|không nhớ)", re.IGNORECASE)
QUALITY_MAX_TOKENS = 120


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("conversations", [])
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of conversations")
    return data


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có hoặc expected rỗng.

    So khớp sau khi chuẩn hoá Unicode NFC + casefold.
    """

    if not expected:
        return 0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic offline trong thang 0–5 (KHÔNG phải đánh giá ngữ nghĩa của model thật):

    - Coverage (0–3): 3 × tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời.
    - Concise (0–1): +1 nếu câu trả lời không rỗng và ≤ QUALITY_MAX_TOKENS token.
    - Confident (0–1): +1 nếu câu trả lời không rỗng và không thừa nhận thiếu thông tin.
    Chuỗi rỗng → 0. Kết quả được kẹp trong [0, 5].
    """

    if not (answer or "").strip():
        return 0.0
    coverage = 3 * _hits(answer, expected) / len(expected) if expected else 0.0
    concise = 1.0 if estimate_tokens(answer) <= QUALITY_MAX_TOKENS else 0.0
    confident = 0.0 if _UNKNOWN_MARKERS.search(answer) else 1.0
    return round(max(0.0, min(5.0, coverage + concise + confident)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên một suite theo giao thức thống nhất.

    1. Mỗi conversation: nạp toàn bộ `turns` vào một training thread riêng.
    2. Ngay sau đó hỏi từng câu recall, MỖI câu một thread mới chưa có message.
       Agent chỉ nhận `question`; `expected_contains` chỉ dùng trong hàm chấm.
    3. Cộng token/prompt/compaction của mọi thread (training + recall).
    4. Memory growth = tổng kích thước profile của mọi user trong suite (sau − trước).
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    for index, conv in enumerate(conversations):
        conv_id = str(conv.get("id", index))
        user_id = conv["user_id"]
        train_thread = f"{conv_id}::train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    growth = sum(agent.memory_file_size(user) - size_before[user] for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    header = "| " + " | ".join(label for label, _ in COLUMNS) + " |"
    divider = "|---|" + "---:|" * (len(COLUMNS) - 1)
    lines = [header, divider]
    for row in rows:
        values = []
        for _, attr in COLUMNS:
            value = getattr(row, attr)
            values.append(f"{value:.3f}" if attr == "recall_score" else f"{value:.2f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _suite_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversations / {turns} turns / {recalls} recall questions"


def run_suite(conversations: list[dict[str, Any]], base_config) -> list[BenchmarkRow]:
    """Mỗi agent của suite chạy trên một thư mục state tạm mới (tự dọn khi xong)."""

    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = dataclasses.replace(base_config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    suites = (
        ("Standard benchmark", root / "lab/raw-data/conversations.json"),
        ("Long-context stress benchmark", root / "lab/raw-data/advanced_long_context.json"),
    )
    print("Day18 Track3 — Memory Systems benchmark (offline, deterministic)")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}, estimator=ceil(chars/4)"
    )
    for title, path in suites:
        conversations = load_conversations(path)
        print(f"\n## {title} — {path.name}: {_suite_stats(conversations)}\n")
        print(format_rows(run_suite(conversations, config)))
    print(
        "\nQuality (0–5) = 3 × coverage + 1 nếu ≤ "
        f"{QUALITY_MAX_TOKENS} token + 1 nếu không thừa nhận thiếu thông tin (heuristic offline)."
    )


if __name__ == "__main__":
    main()
