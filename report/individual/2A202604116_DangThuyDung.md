# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Đặng Thùy Dung
- MSSV: 2A202604116
- Link repo và commit code đã chạy: https://github.com/dtdung14/K5-L3B-Track3-DAY18-DangThuyDung-2A202604116-MemorySystems4Agent — commit code + log: `137b1b8`
- Môi trường: Python 3.13.7 (`.venv`), Windows 11, chạy hoàn toàn offline.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

**Ba lớp memory, ba phạm vi khác nhau**

| Lớp | Nơi lưu | Phạm vi | Cài đặt |
|---|---|---|---|
| Short-term (recent) | RAM, theo thread | một thread | `CompactMemoryManager.state[key]["messages"]` |
| Compact summary | RAM, theo thread | một thread | `CompactMemoryManager._compact`, `summary_facts` + `summary_notes` |
| Persistent profile | `state/profiles/<user>/User.md` | mọi thread, mọi instance | `UserProfileStore`, `upsert_facts` |

- **Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng → 0. Dùng chung cho Baseline, Advanced, compact và benchmark.
- **Định dạng hồ sơ** (`render_profile` / `parse_profile`): markdown, mỗi fact một dòng `- **<Nhãn>**: <giá trị>` theo `PROFILE_FIELDS`. Field đơn (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) bị **thay thế** khi có giá trị mới → correction có hiệu lực. Field danh sách (`response_style` tối đa 4 mục, `interests` tối đa 8) được **tích lũy**, bỏ mục trùng/bị bao trùm (`merge_facts`).
- **Bảo vệ đường dẫn** (`UserProfileStore._slug`): ID chỉ gồm `[a-z0-9_-]` được dùng nguyên; ID khác (có `/`, `\`, `..`, `:`, chữ hoa...) được thay ký tự lạ bằng `_` và gắn 12 ký tự SHA-256 của ID gốc. Không thể thoát `root_dir`, và hai ID khác nhau (kể cả chỉ khác hoa/thường trên Windows) không dùng chung file. `path_for` vẫn kiểm `is_relative_to(root)` lần cuối. File ghi bằng bytes UTF-8 để `\n` không bị đổi thành `\r\n` trên Windows (giữ `file_size` ổn định).
- **Trích fact** (`extract_profile_updates`), heuristic theo câu:
  - Bỏ câu hỏi (`?`, "có … không", "là gì", "con gì"...) và câu giả định ("Nếu …").
  - Nơi ở: chỉ nhận địa danh (từ `find_known_locations`) đứng ngay sau cue cư trú (`ở`, `sống ở`, `sang`, `nơi ở hiện tại là`). Loại nếu **mệnh đề phía trước** (tính từ dấu phẩy/`chứ`/`nhưng`/`dù`) chứa phủ định ("không còn", "lúc đầu", "trước đó", "cũ") hoặc ngữ cảnh di chuyển ("họp", "công tác", "bay ra"). Ví dụ "Hà Nội chỉ là nơi đi họp" và "từ Huế sang Đà Nẵng" chỉ giữ Đà Nẵng.
  - Nghề: cụm `<từ> engineer/manager/developer/...`; loại khi mệnh đề có phủ định; nếu câu có "đùa" thì chỉ nhận nghề được khẳng định rõ ("nghề của mình vẫn là …").
  - Tên, style, interests (chỉ giữ mục có từ kỹ thuật), đồ uống, món ăn, thú cưng bằng regex có neo ngữ cảnh ("mình tên là", "đồ uống yêu thích là", "mình nuôi"...).
- **Compact** (`CompactMemoryManager.append/_compact`): sau mỗi `append`, nếu `tokens(summary) + Σ tokens(messages) > threshold` và còn message cũ hơn `keep_messages` thì chuyển phần cũ vào summary và tăng `compactions` của đúng thread. Summary gồm (1) fact trích từ phần bị nén, **gộp với fact của summary trước** nên không mất fact cũ qua nhiều lần nén, và (2) tối đa 6 ghi chú ngắn (~60 ký tự) → kích thước summary bị chặn, không phình theo độ dài thread.
- **Baseline** (`agent_baseline.py`): lịch sử theo `thread_id`, không đọc `user_id`, không tạo file. Prompt mỗi lượt = toàn bộ lịch sử thread (message hiện tại tính một lần).
- **Advanced** (`agent_advanced.py::_reply_offline`): trích fact → `upsert_facts` vào `User.md` → append user vào compact → đo prompt = `User.md` + summary + recent → trả lời từ hồ sơ trên đĩa → append assistant → cộng counter. Key compact nội bộ là `(user_id, thread_id)` nên hai user dùng trùng tên thread không lẫn lịch sử; `compaction_count(thread_id)` cộng mọi key của thread đó.
- **Response offline** (`memory_store.answer_from_facts`): dùng chung cho cả hai agent, chỉ khác nguồn fact (Baseline: fact từ lịch sử thread; Advanced: `User.md`). Câu hỏi về field đã biết → liệt kê đúng **một** giá trị hiện tại; field chưa biết → "Chưa có thông tin về: …" (không đoán); câu khẳng định → "Đã ghi nhận.". Nhờ dùng chung, chênh lệch recall trong benchmark chỉ đến từ memory.

## Hai bảng benchmark CP4

Log đầy đủ: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt) (`compact_threshold_tokens=600`, `compact_keep_messages=4`).

**Standard** — 10 conversations / 101 turns / 14 recall questions

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2284 | 10013 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2477 | 23531 | 1.000 | 5.00 | 681 | 0 |

**Long-context stress** — 1 conversation / 16 turns / 3 recall questions

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2750 | 22063 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2925 | 9812 | 1.000 | 5.00 | 671 | 13 |

**Định nghĩa phép đo**

- **Recall** (`recall_points`): chuẩn hóa Unicode NFC + `casefold()` cả câu trả lời và chuỗi kỳ vọng; đủ tất cả = 1, một phần = 0.5, không có hoặc expected rỗng = 0. Bảng là trung bình trên mọi câu recall.
- **Quality 0–5** (`heuristic_quality`) = `3 × (tỉ lệ chuỗi kỳ vọng xuất hiện)` + `1` nếu câu trả lời ≤ 120 token + `1` nếu không thừa nhận thiếu thông tin; chuỗi rỗng = 0. Đây là heuristic offline, **không** phải đánh giá ngữ nghĩa của model thật: nó không phạt câu trả lời dài dòng dưới 120 token, không kiểm ngữ pháp/giọng văn. Vì vậy Advanced đạt 5.00 tuyệt đối, còn Baseline đạt 1.00 (chỉ được điểm ngắn gọn).
- **Agent tokens only**: Σ `estimate(user) + estimate(assistant)` của mọi lượt, gồm cả lượt recall; không cộng lịch sử lặp lại.
- **Prompt tokens processed**: Σ context thực dùng ở từng lượt (Baseline: toàn bộ lịch sử thread; Advanced: `User.md` + summary + recent, message hiện tại tính một lần). Không có system prompt trong mô phỏng offline.
- **Compactions / Memory growth**: cộng trên mọi training + recall thread; memory growth = Σ kích thước `User.md` của mọi user trong suite sau − trước.
- **Giao thức** (`run_agent_benchmark`, `run_suite`): hai agent nhận cùng conversations theo cùng thứ tự; mỗi conversation một training thread; ngay sau đó mỗi câu recall một thread mới; agent chỉ nhận `question`, `expected_contains` chỉ đi vào hàm chấm. Mỗi cặp (suite, agent) chạy trên một `TemporaryDirectory` mới qua `dataclasses.replace(config, state_dir=...)` nên không dùng lại `state/` đã học và tự dọn khi xong.
- **Đối chiếu hai lần chạy**: chạy `benchmark.py` hai lần, `diff` hai output → giống hệt từng byte (offline xác định, state sạch).

## Phân tích và test CP5

- **Recall qua instance mới**: Advanced trả lời từ `User.md` trên đĩa chứ không từ dict trong RAM, nên instance mới + thread mới vẫn đủ 17/17 câu. Baseline đạt 0 vì mọi câu recall ở thread mới — đúng vai trò đối chứng (trong cùng thread Baseline vẫn nhớ, ví dụ hỏi lại trong thread `conv-03` vẫn trả "Huế").
- **Vì sao Advanced tốn hơn ở hội thoại ngắn** (Standard: 23531 so với 10013, ×2.35): mỗi conversation chỉ ~10 lượt ngắn nên không lần nào vượt ngưỡng 600 → 0 compaction, không có gì để tiết kiệm; trong khi `User.md` (tới ~680 byte ≈ 140–150 token) được nạp vào **mọi** lượt, kể cả 14 lượt recall. Chi phí cố định của persistent memory lớn hơn lịch sử ngắn mà Baseline phải gửi lại.
- **Compact ở thread dài** (Stress: 9812 so với 22063, giảm ~55.5%): Baseline gửi lại toàn bộ lịch sử nên prompt tăng theo bậc hai số lượt; Advanced compact 13 lần, prompt mỗi lượt bị chặn ở khoảng `profile + summary (bị chặn) + 4 recent`. Test riêng xác nhận prompt Baseline tăng đơn điệu và Advanced < ½ Baseline trên 30 lượt dài.
- **Agent tokens only** của Advanced cao hơn một chút (2477 vs 2284; 2925 vs 2750) vì câu trả lời recall có nội dung dài hơn "Chưa có thông tin…". Token hội thoại khác token prompt: số trước đo lượng chữ trao đổi, số sau đo lượng context bị xử lý lặp lại.
- **Memory growth**: 681 và 671 byte là chi phí thật, tăng theo số fact. Field style lưu nguyên văn câu nên dài nhất; tôi chặn ở 4 mục để không phình vô hạn, đổi lại có thể quên một preference cũ còn đúng.
- **Rủi ro fact sai / summary mất thông tin**:
  - Extraction là heuristic: chỉ nhận địa danh có trong `KNOWN_LOCATIONS` và nghề dạng "X engineer/manager/...". Cách nói khác ("mình dọn về Quy Nhơn rồi" không có cue, nghề tiếng Việt như "bác sĩ") sẽ bị bỏ sót; một câu khẳng định sai sẽ ghi đè fact đúng vì field đơn "mới thắng cũ".
  - Style lưu nguyên văn có thể kèm rác (ví dụ "giải thích benchmark, bạn thử nêu thêm một ví dụ số liệu minh họa" — đúng là preference nhưng dài).
  - Summary chỉ giữ fact theo schema + 6 ghi chú đầu câu; chi tiết khác (số liệu tin tức trong stress test) bị mất sau compact. Prompt giảm không chứng minh summary giữ đủ nội dung.
  - Recall so khớp chuỗi: câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn được điểm, nên test của tôi kiểm thêm chuỗi **không** được xuất hiện.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log [`pytest-student.txt`](../../lab/results/pytest-student.txt): 4 passed; log core [`pytest-core.txt`](../../lab/results/pytest-core.txt): 27 passed). Dữ liệu cố ý **ngoài dataset** (Bảo Châu, Cần Thơ → Vũng Tàu, data engineer, "Solution architect chỉ là câu đùa", user thứ hai Minh Khoa / Đà Lạt):

1. `test_user_markdown_read_write_edit`: đọc user chưa có file = "", edit chỉ thay lần đầu, edit chuỗi không có trả False và không đổi file, `file_size` đúng byte UTF-8, "Chau"/"chau" khác file, ID nguy hiểm không thoát root; hồ sơ do agent ghi phản ánh correction (có "vũng tàu", không còn "cần thơ") kể cả sau câu hỏi chứa địa danh cũ.
2. `test_compact_trigger`: ≥ 2 compaction, recent đúng nội dung + thứ tự, summary vẫn giữ tên và nghề từ message đầu, summary ngắn hơn phần lịch sử bị thay; thread khác counter 0; hai user cùng tên thread không lẫn.
3. `test_cross_session_recall`: instance mới + thread mới trả đúng tên/nơi ở/nghề hiện tại và **không** chứa fact cũ, nơi đi họp, nghề đùa hay thông tin của user khác; Baseline nhớ trong thread, quên ở thread mới, không tạo `User.md`.
4. `test_compact_reduces_prompt_load_on_long_thread`: prompt Baseline từng lượt tăng dần và tổng = Σ từng lượt; Advanced có compaction và prompt < ½ Baseline.

**Một lỗi đã tìm và sửa**: lúc đầu tôi đưa "còn" vào danh sách ranh giới mệnh đề. Với câu "giờ mình đang ở Huế chứ **không còn** ở Đà Nẵng", mệnh đề trước "Đà Nẵng" bị cắt thành " ở " → mất phủ định → hồ sơ ghi nhầm nơi ở là Đà Nẵng (tương tự "MLOps engineer chứ không còn là backend engineer" → ghi nhầm backend). Phát hiện bằng cách in fact trích ra sau từng conversation của dataset. Sửa: bỏ "còn" khỏi `_CLAUSE_BOUNDARY`. Kiểm lại: trace dataset cho Huế/MLOps đúng; ngoài ra tôi làm **mutation check** — đưa lỗi trở lại thì `test_user_markdown_read_write_edit` fail (nhờ ca "Giờ mình đang ở Vũng Tàu chứ không còn ở Cần Thơ nữa."), bỏ lỗi thì pass. Lần đầu viết test, ca correction của tôi đặt nơi mới *sau* nơi cũ nên test không bắt được lỗi — đây là lý do tôi thêm ca thứ tự ngược. Các lỗi khác đã sửa: `_clean_value` cắt mọi thứ sau chữ "đó"; câu "…mình nuôi con gì." (không có "?") bị trích thành thú cưng = "gì"; câu hỏi "nơi mình đang sống" không được nhận là hỏi nơi ở.

## Bonus và tự đánh giá

Không thực hiện bonus (B1 confidence threshold, B2 memory decay, B3 live mode). `_maybe_build_langchain_agent` chỉ để lại hướng làm.

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | Estimator | 5/5 |
| C2 | CRUD + đường dẫn | 10/10 |
| C3 | Compact | 14/15 — summary bị chặn kích thước nên mất chi tiết ngoài schema |
| C4 | Baseline + counter | 10/10 |
| C5 | Persistent recall | 15/15 |
| C6 | Correction, nhiễu, tách user | 9/10 — heuristic phụ thuộc cue/danh sách địa danh |
| C7 | Định nghĩa chỉ số | 9/10 — quality heuristic dễ bão hòa ở 5.00 |
| C8 | Giao thức benchmark | 10/10 |
| C9 | Test cá nhân | 5/5 |
| C10 | Báo cáo + bằng chứng | 9/10 |
| | **Bắt buộc** | **96/100** |
| | **Bonus** | **0/10** |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Claude Opus 5.5) trong VS Code. AI đọc đề/contract/test, đề xuất và viết phần lớn code CP1–CP5 (`memory_store.py`, hai agent, `benchmark.py`, test cá nhân) cùng bản nháp báo cáo này.
- **Cách kiểm chứng**: chạy autograder theo từng checkpoint (`-m cp1` … `cp4`), in fact trích ra sau từng conversation của cả hai dataset để soát correction/nhiễu, chạy giao thức benchmark thử và đọc từng câu trả lời recall, mutation check cho test cá nhân, chạy benchmark hai lần và `diff`, `check_frozen.py` báo 39/39 OK.
- **Tài liệu**: `docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, helper `lab/src/vi_text.py`.
- **Khó khăn và quyết định tự giải thích**: (1) tách mệnh đề để xử lý phủ định trong câu đính chính tiếng Việt; (2) chọn thay thế cho field đơn nhưng tích lũy cho style/interests; (3) dùng chung một hàm trả lời cho hai agent để phép so sánh công bằng; (4) chấp nhận Advanced tốn prompt hơn ở hội thoại ngắn — có thể giảm bằng cách chỉ nạp các field liên quan đến câu hỏi, nhưng tôi giữ nạp toàn bộ hồ sơ cho đơn giản và đúng contract.
