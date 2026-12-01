# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Công Tĩnh · **MSSV:** 2A202603373 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4.1-mini`, `MODEL_FAST=gpt-4o-mini`

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - **Tính công bằng:** Cả 6 hệ thống (`closed_book`, `flat`, `agentic`, `wiki`, `graph`, `hybrid`) đều gọi chung client `llm.chat()`, dùng chung generator `MODEL_STRONG` (`gpt-4.1-mini`), cùng `max_tokens` và cùng prompt hệ thống `ANSWER_SYSTEM` (`flat_rag.generate()`), chỉ khác nhau ở phần ngữ cảnh (`context`) đưa vào. Trước mỗi câu hỏi, `benchmark.run_one()` gọi `llm.reset_usage()` để tách riêng chi phí của hệ thống với chi phí của `judge`; đồng thời `llm_cache.jsonl` lưu lại thời gian gọi gốc (`sec`) nên khi cache hit vẫn tính đúng độ trễ.
   - **Cộng token song song:** Mỗi worker thread lưu bộ đếm cục bộ qua `threading.local()` (`_local.usage`). Trong `llm.imap()`, khối `finally` thu hồi `child = reset_usage()` và dùng khóa `_lock` gọi `_merge(parent, child)` để cộng dồn `calls`, `input_tokens`, `output_tokens`, `seconds` và `by_tier` vào bộ đếm `Usage` của luồng cha.
2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - **Metadata:** Gồm `slug`, `url`, `title`, `section`, `prev`, `next`, `links` (danh sách slug được liên kết nội bộ), `symbols` (các anchor API dạng `Chart.expand`) và `markdown`.
   - **Nơi sử dụng:** `prev`/`next` và `links` dùng trong tool `follow_links` của **Agentic RAG (Part 3)** để agent duyệt sang trang kế tiếp/liên kết, và tạo các cạnh `NEXT`, `LINKS_TO` ở lớp deterministic của **Knowledge Graph (Part 5)**. `symbols` tạo node `sym:<symbol>` miễn phí nối cạnh `MENTIONS` từ trang và tách cạnh `MEMBER_OF` tới `obj:<object>` ở **Part 5**.
3. **Các loại câu hỏi trong `questions.json`; loại nào đoán flat RAG sẽ thua?**
   - Bộ 25 câu gồm 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2) và `conflict` (1).
   - **Dự đoán:** `flat` RAG chỉ lấy top-6 chunk theo độ tương đồng từ khóa một lần nên dễ thua ở `multi_hop` / `cross_component` (thông tin nằm rải nhiều trang), `aggregation` (cần gom đủ danh sách), và `conflict` (dễ lấy lệch về một phía mà bỏ sót trang mâu thuẫn).

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng cộng** | **110** |

Trang dài nhất / ngắn nhất: **`graph-nexus-timeline-js-api` (41.246 ký tự)** / **`examples-teammessages` (105 ký tự)** · Số cặp gần trùng: **16 cặp** (Jaccard ≥ 0.5 trên shingle 5 từ, cao nhất 0.98) · Top symbol: **`Chart.load` (12 trang)**, tiếp theo là `Chart.layout` (10) và `Chart.foreground` (8).

Nhận xét:
- **Trùng lặp nội dung cao giữa các biến thể framework:** Có 16 cặp trang gần trùng (như cặp `handling-time` đạt Jaccard 0.98 và `time-zones` đạt 0.92 giữa `timeline-js` và `timeline-react`), dễ làm chunk-level retrieval lấy nhầm tài liệu của framework khác nếu thiếu ngữ cảnh tiêu đề.
- **Chênh lệch độ dài gần 400 lần và phân tán symbol:** Các trang tham chiếu API lớn (41.246 ký tự) bị cắt thành nhiều mảnh nhỏ làm mất ngữ cảnh tham số, trong khi các symbol lõi như `Chart.load` xuất hiện rải rác ở 12 trang khác nhau nên dễ nhầm trang ví dụ với trang định nghĩa API.
- **Mâu thuẫn giữa các trang:** Thông tin về dependency của PDF export không nhất quán giữa ba trang (xem mục 4), nên retrieval lấy một phần ngữ cảnh dễ trả lời lệch một phía.

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Loại | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|---|
| `q01` | `single_hop` | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| `q02` | `single_hop` | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| `q06` | `multi_hop` | `graph-nexus-features-self-links`, `graph-nexus-features-graph-centrality` | Có (2/2) | Có (2/2) |
| `q09` | `cross_component` | `graph-nexus-basics-map-mode`, `graph-nexus-basics-combos` | Một phần (1/2) | Một phần (1/2) |
| `q10` | `cross_component` | `graph-nexus-features-3d-view`, `graph-nexus-basics-map-mode` | Một phần (1/2) | Một phần (1/2) |
| `q11` | `conflict` | `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-integrations-third-party-libraries` | **Một phần (2/3)** | **Có đủ (3/3)** |
| `q14` | `cross_component` | `graph-nexus-timeline-react-migration`, `graph-nexus-timeline-js-migration` | Có (2/2) | Có (2/2) |
| `q18` | `multi_hop` | `graph-nexus-about-deprecation-process`, `graph-nexus-installing-upgrading` | Một phần (1/2) | Một phần (1/2) |
| `q23` | `multi_hop` | `graph-nexus-about-performance`, `graph-nexus-basics-combos`, `graph-nexus-basics-layout-basics` | Có (3/3) | Có (3/3) |

- **Kết quả tổng hợp trên toàn bộ 23 câu có gold page:** Gold-page recall trung bình của `heading` đạt **93,48%** (`0.9348`), cao hơn `fixed` (**92,03%**, `0.9203`). Chiến lược `heading` đưa đúng trang gold vào top-6 tốt hơn — điển hình ở `q11` (`conflict`), `heading` lấy đủ cả 3/3 trang gold (`100%`) trong khi `fixed` chỉ lấy được 2/3 (`67%`) do cắt ngang ranh giới các mục ngắn.
- **Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**
  - **Breadcrumb (`Title > H2 > H3`):** Gắn tên trang và tiêu đề mục cha vào đầu mỗi chunk giúp bảo toàn ngữ cảnh khi mục con chỉ dùng đại từ hoặc từ khóa ngắn, đồng thời phân biệt được các chunk trùng nội dung giữa `Timeline JS` và `Timeline React`.
  - **Tokenizer tách `camelCase` và `dotted.names`:** Biến các định danh như `GraphNexus.webGLSupport` thành cả token nguyên gốc lẫn các từ con (`graph`, `nexus`, `web`, `gl`, `support`), giúp khớp được cả câu hỏi dùng tên hàm chính xác lẫn câu hỏi diễn đạt bằng ngôn ngữ tự nhiên ("check WebGL support").

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (*"How do I check WebGL support?"*) | 1 | `search(câu hỏi)` → `judge: sufficient=True -> answer()` | Judge xác nhận bằng chứng đã đủ ngay bước 1 (`action == "answer"`). |
| `q07` (đa bước; không câu nào gọi `follow_links`) | 2 | `search(câu hỏi)` → `search("centrality measures link direction")` → `answer()` | Judge thấy thiếu thông tin về hướng liên kết ở bước 1 nên gọi `search` bổ sung, sau đó xác nhận đủ ở bước 2. |
| `q24` (unanswerable) | 3 | `search(câu hỏi)` → `search("commercial Nexus license cost per developer seat")` → `search("commercial Nexus license cost")` → `search("commercial Nexus license pricing")` | Truy vấn cuối không thêm chunk mới nào vào `evidence` (bị kẹt), `sufficient=False` nên generator từ chối trả lời. |

- **Về `follow_links`:** Trong toàn bộ 25 câu (kể cả các câu đa chặng như `q17`, `q18`, `q23`), **không câu nào kích hoạt `follow_links`**. Nguyên nhân là `judge` (`gpt-4o-mini`) mặc định ưu tiên hành động `search` với truy vấn từ khóa mới cho phần thông tin còn thiếu (`missing`), vì tìm kiếm BM25 trực tiếp trên toàn bộ 110 trang cho kết quả nhanh và trúng đích hơn so với việc liệt kê liên kết của một trang rồi mới đọc tiếp; ngoài ra ở `q14`, judge còn lặp lại truy vấn `search` gần như đồng nghĩa dẫn đến dừng sớm do kẹt.
- **Chi phí so với `flat`:** Trung bình trên 25 câu, `agentic` thực hiện **2,2 lời gọi LLM/câu** (tăng thêm **1,2 lời gọi** fast model so với 1,0 của `flat`), tiêu thụ **1.863 input / 119 output tokens** so với **1.000 input / 86 output tokens** của `flat` (+863 token vào, +33 token ra; chi phí tăng nhẹ từ **$0.0005** lên **$0.0006/câu** và độ trễ trung bình tăng từ **4,48s** lên **8,04s**).

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được:** Trích nguyên văn từ `data/wiki/_lint.md`:
  - `- **map-mode**: OpenStreetMap tiles are used by default and licensed under ODbL [graph-nexus-basics-map-mode] with no conflicts found.`
  - `- **map-mode**: No conflicts regarding Leaflet version requirements or map behavior were found across sources.`
  - Cả hai dòng đều do model compile tự viết với nội dung *"no conflicts found"*, nên chỉ số `conflict_lines: 2` là dương tính giả: wiki không phát hiện được mâu thuẫn thật nào.
- **Mâu thuẫn thật về PDF export, kiểm tra trên trang gốc (`data/raw/`):**
  - `graph-nexus-features-pdf-export.md`, dòng 20 (mục Dependencies): *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*
  - `graph-nexus-about-security.md`, dòng 27: *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*
  - `graph-nexus-integrations-third-party-libraries.md`: dòng 20 ghi *"Nexus has no required third-party runtime dependencies"* nhưng dòng 25 lại ghi *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*, tức là chính trang này cũng tự mâu thuẫn.
  - Wiki không gắn nhãn `CONFLICT:` cho mâu thuẫn này; ở câu `q11`, hệ thống `wiki` chỉ đạt `0.5` điểm.
- **Chi phí index wiki (`out/index_costs.json`):** **132 lời gọi** (110 fast + 22 strong), **188.295 token vào / 42.790 token ra**, tổng thời gian LLM **923,4s**, chi phí **$0.0907** (phát hiện 16 trang gần trùng).

## 5. Knowledge graph

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node: `Page` (110), `Section` (11), `Symbol` (266), `Object` (11) | 398 | `deterministic` |
| Node: `Feature` (282), `Option` (249), `Value` (200), `Method` (99), `Component` (65), `Library` (60), `Event` (36), `Mode` (25) | 1.016 | `llm` |
| Edge: `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1.242 | `deterministic` |
| Edge: `CONFIGURED_BY` (372), `REQUIRES` (207), `PART_OF` (138), `DEFAULT_IS` (136), `IGNORES` (58), `ALTERNATIVE_TO` (49), `INCOMPATIBLE_WITH` (16), `REPLACED_BY` (13) | 989 | `llm` |
| Edge: `MENTIONED_IN` (1.395), `RELATED` (492) | 1.887 | `derived` |
| **Tổng cộng** | **1.414 nodes / 4.118 edges** | **3 lớp** |

Chi phí index graph: **110 lời gọi strong**, **116.639 token vào / 69.872 token ra**, **$0.1585**.

- **Tỉ lệ triple bị loại:** Tổng số triple thô LLM sinh ra là **1.024**; bị loại vì **sai ontology** (quan hệ ngoài `RELATIONS` hoặc thiếu thực thể) là **25 triple (2,4%)**, bị loại vì **sai evidence** (`evidence_ok < 0.7` hoặc không có trong trang) là **6 triple (0,6%)**, và giữ lại **989 triple** hợp lệ.
- **3 triple hữu ích nhất:**
  1. `chart.expand -[REQUIRES]-> chart.merge` (`[graph-nexus-basics-loading-data]` — *"chart.expand() runs a merge followed by a layout"*)
  2. `3D View -[CONFIGURED_BY]-> view3d options object` (`[graph-nexus-features-3d-view]` — *"view3d can be an object instead of true: fog, shading, labelMinRadius"*)
  3. `heatmap -[CONFIGURED_BY]-> heatmapThreshold` (`[graph-nexus-timeline-js-heatmap]` — *"The heatmap view shows when there are more than 100 events in the active range. You can change the default number of events with the `heatmapThreshold` option."*)
- **1 triple sai/nhiễu lọt qua bộ lọc, và vì sao lọt:**
  - `3D view -[CONFIGURED_BY]-> Drag to rotate, right drag to pan, scroll to zoom` (`[examples-centrality]` — *"3D view lays the network out in depth. Drag to rotate, right drag to pan, scroll to zoom."*).
  - **Vì sao lọt:** Bộ lọc chỉ kiểm tra tên quan hệ nằm trong tập `RELATIONS` (`CONFIGURED_BY` hợp lệ) và chuỗi `evidence` xuất hiện trong trang (`evidence_ok == True`), nhưng không kiểm tra tính nguyên tử của thực thể đuôi (`tail`), cũng không kiểm tra evidence có chứng minh quan hệ hay không. Vì vậy cả một câu hướng dẫn thao tác chuột trên UI vẫn bị gán thành thực thể cấu hình.

## 6. GraphRAG

- **`q11` (*"Does PDF export require any third-party library?"*):**
  - Với `HUB_DEGREE = 40`, subgraph thu được **216 nodes, 414 edges** từ 6 seed (`ent:pdf export`, `ent:require`, `ent:export`, `page:graph-nexus-integrations-third-party-libraries`, `page:graph-nexus-about-security`, `page:graph-nexus-basics-architecture`). Trong lần chạy CLI, 6 trang (`MAX_PAGES = 6`) được chọn là: `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-basics-architecture`, `graph-nexus-integrations-third-party-libraries`, `graph-nexus-basics-loading-data`, `graph-nexus-installing-graph-nexus-and-typescript` (trong lần chạy benchmark, hai trang cuối là `graph-nexus-timeline-react-export` và `graph-nexus-timeline-js-api`; cả 3 trang gold đều có mặt).
  - **So với top-6 của `flat`** (`graph-nexus-integrations-third-party-libraries`, `graph-nexus-about-security`, `graph-nexus-basics-architecture`, `graph-nexus`, `graph-nexus-features-chart-export`, `graph-nexus-features-pdf-export`): Cả hai đều truy hồi đủ 3 trang gold (`recall = 100%`). `graph` xếp `graph-nexus-features-pdf-export` lên đầu (nhờ seed `ent:pdf export`), nhưng 2–3 vị trí cuối là các trang chỉ liên quan gián tiếp qua bước nhảy đồ thị. Dù có đủ cả hai phía của mâu thuẫn trong ngữ cảnh, câu trả lời của `graph` vẫn khẳng định *"requires PDFKit"* và chỉ đạt `0.5` điểm.
- **Bỏ hub cut-off (`HUB_DEGREE = 10^9`):**
  - Subgraph phình to gần gấp đôi: **216 → 384 nodes**, **414 → 868 edges**, do BFS đi xuyên qua các node bậc cao.
  - Danh sách 6 trang đưa vào ngữ cảnh (giới hạn bởi `MAX_PAGES = 6`, xếp theo số fact trích dẫn) không đổi, nên bỏ cut-off không thêm trang hữu ích nào mà chỉ làm tăng kích thước subgraph và số fact ứng viên phải xếp hạng.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 50% | 0% | 4.93 | 1.0 | 52 / 46 | 0.0001 | 0 |
| flat | 96% | 93% | 4.48 | 1.0 | 1000 / 86 | 0.0005 | 0 |
| agentic | 98% | 92% | 8.04 | 2.2 | 1863 / 119 | 0.0006 | 0 |
| wiki | 84% | 90% | 4.16 | 1.0 | 1882 / 71 | 0.0009 | 0 |
| graph | 94% | 83% | 4.40 | 1.0 | 2639 / 89 | 0.0012 | 0 |
| hybrid | 96% | 98% | 8.71 | 1.0 | 2780 / 88 | 0.0013 | 0 |

*(Bảng đầy đủ theo loại câu và điểm từng câu: xem `out/benchmark.md`.)*

1. **Hệ thống thắng ở từng loại câu, và vì sao:**
   - `agentic` cao nhất toàn cục (**98%**) và là hệ duy nhất đạt **100%** ở `aggregation`. Toàn bộ chênh lệch với `flat` (**96%**) đến từ một câu là **`q07`**: `flat` lấy 4 trang (`recall = 1.0`) nhưng top-6 chunk chỉ bao phủ `PageRank` và `EigenCentrality` (bỏ sót `Betweenness`) nên chỉ được `0.5`; `agentic` chạy thêm truy vấn `search("centrality measures link direction")` để kéo đúng chunk chứa `Betweenness` (`directed:true`) vào ngữ cảnh (gồm 3 trang, là tập con của 4 trang của `flat`), nhờ đó trả lời đủ cả 3 độ đo và đạt `1.0`.
   - `flat`, `agentic`, `hybrid` cùng đạt **100%** ở `single_hop`, `multi_hop`, `cross_component` và `unanswerable`. Trên `q14` (`cross_component`), `graph` chỉ được `0.5` với `recall = 0%` do chuỗi thực thể không nối tới trang gold, trong khi `hybrid` bổ sung chunk BM25 nên đạt `1.0`. Ở `unanswerable` (`q24`, `q25`), cả 5 hệ thống retrieval đều đạt `100%` nhờ chỉ dẫn từ chối, còn `closed_book` đạt `0%`.
   - Nhóm `conflict` (`q11`): mọi hệ thống retrieval đều đạt `0.5` — generator khẳng định cần thư viện bên thứ ba mà không nêu tuyên bố ngược lại trên `graph-nexus-features-pdf-export`.
   - Bonus *"graph thắng có lý do"*: trên nhóm `multi_hop + cross_component + conflict`, `graph`/`hybrid` không hơn `flat` ≥ 15 điểm phần trăm, nên không đạt điều kiện.
2. **Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:**
   - **Không hoàn toàn:** `wiki` có **90% gold-page recall** (cao hơn `graph` 83%) nhưng accuracy chỉ **84%** (thấp hơn `graph` 94%).
   - **Recall cao mà vẫn sai:** `wiki` `q15` có `recall = 100%` nhưng `score = 0.0` — bước biên dịch đã nén mất thông số `focal distance` nên model trả lời *"The documentation does not cover this"*; `wiki` ở `q13`, `q18`, `q21`, `q22` đều `recall = 100%` nhưng chỉ `0.5`. `flat` `q07` (`recall = 1.0`, điểm `0.5`) và `q11` ở mọi hệ (`recall = 1.0`, điểm `0.5`) cũng thuộc dạng này.
   - **Ngược lại:** `graph` ở `q13` và `q18` có `recall = 0%` nhưng vẫn đạt `1.0`, vì fact từ triple (kèm `evidence`) đến từ trang khác có cùng nội dung (ví dụ bản sao `timeline-react-*` của trang gold `timeline-js-*`).
3. **Điểm hoà vốn của wiki / graph:**
   - **Không bao giờ hòa vốn:** Chi phí index một lần là **$0.0907** (`wiki`) và **$0.1585** (`graph`). Lúc truy vấn, `wiki` (**$0.0009/câu**, 1.882 input tokens) và `graph` (**$0.0012/câu**, 2.639 input tokens) đều đắt hơn `flat` (**$0.0005/câu**, 1.000 input tokens) vì ngữ cảnh dài gấp 1,9–2,6 lần. Khoản tiết kiệm mỗi câu là âm ($\Delta = -\$0.0004$ và $-\$0.0007$), nên chi phí index không bao giờ được bù lại.
4. **Kiểm tra tay judge:** Đồng ý với judge **3/5 (60%)**:
   - `closed_book q04` (judge chấm `1.0`): **Không đồng ý** — đáp án chuẩn là `lens` cho circular combo và `grid` cho rectangular combo, nhưng model bịa `radial/circular` và vẫn được chấm `1.0`.
   - `closed_book q20` (judge chấm `1.0`): **Không đồng ý** — hàm đúng là `GraphNexus.info()`, nhưng model trả lời sai thành `nexusClient.info()` và judge vẫn cho `1.0`.
   - `wiki q15` (judge chấm `0.0`): **Đồng ý** — model từ chối trả lời sai trong khi tài liệu có nêu rõ thông số `1500 world units`.
   - `graph q11` (judge chấm `0.5`): **Đồng ý** — model chỉ trả lời một phía (`PDFKit`) mà bỏ qua mâu thuẫn với trang `pdf-export`.
   - `flat q24` (judge chấm `1.0`): **Đồng ý** — từ chối chính xác câu hỏi ngoài tài liệu.
   - **Thiên lệch có thể có khi judge cùng model với generator (`gpt-4.1-mini`):** *Self-preference bias* (ưu ái câu trả lời có văn phong của chính mình, Panickssery et al. 2024) và *verbosity bias* (thiên vị câu trả lời dài, Zheng et al. 2023). Trên dữ liệu này, các ca `q04`/`q20` cho thấy judge còn dễ dãi với câu trả lời nghe hợp lý nhưng sai chi tiết, làm accuracy của `closed_book` (`50%`) bị đánh giá cao hơn thực tế.
5. **Khoảng tin cậy 95% (bootstrap, 1.000 lần lấy mẫu lại 25 câu có hoàn lại):**
   - `agentic - flat`: trung bình **+1,97%** (`+0.0197`), 95% CI = **[0,0%, +6,0%]** (`[+0.0000, +0.0600]`) — **chứa 0**.
   - `flat - graph`: trung bình **+1,99%** (`+0.0199`), 95% CI = **[0,0%, +6,0%]** (`[+0.0000, +0.0600]`) — **chứa 0**.
   - `flat - wiki`: trung bình **+12,14%** (`+0.1214`), 95% CI = **[+4,0%, +24,0%]** (`[+0.0400, +0.2400]`) — **không chứa 0** (`flat` vượt trội `wiki` có ý nghĩa thống kê).
   - `hybrid - flat`: trung bình **0,00%** (`+0.0000`), 95% CI = **[0,0%, 0,0%]** (`[+0.0000, +0.0000]`) — **chứa 0**.
   - Ngoại trừ cặp `flat - wiki`, toàn bộ các khoảng tin cậy khác đều chứa `0`, cho thấy với cỡ mẫu 25 câu chưa đủ bằng chứng thống kê để kết luận `agentic` vượt trội hơn hẳn `flat` hay `graph`.

**Giới hạn của kết quả:** Cỡ mẫu chỉ 25 câu hỏi (nhóm `conflict` có $n=1$, `aggregation` và `unanswerable` có $n=2$, nên sai 1 câu làm điểm nhóm dao động 50–100%), mỗi hệ thống chạy 1 lần duy nhất, judge cùng model với generator, và đơn giá token (`0.4 / 1.6 USD` cho `strong`, `0.15 / 0.6 USD` cho `fast`) lấy từ cấu hình `.env`.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn `flat` RAG (với `heading_chunks` có breadcrumb + BM25 tách `camelCase`) làm kiến trúc mặc định, kết hợp kích hoạt `agentic` retrieval cho các câu hỏi tổng hợp đa ý (`aggregation`), vì trên bộ tài liệu 110 trang này, `flat` RAG đạt 96% accuracy với độ trễ thấp (4,48s), chi phí rẻ nhất ($0.0005/câu) và không tốn chi phí index. `agentic` đạt 98% (chênh lệch chỉ đến từ một câu là `q07`) với thêm trung bình 1,2 lời gọi fast model ($0.0006/câu), tuy nhiên theo kiểm định bootstrap 95% CI (`[0,0%, +6,0%]`, chứa 0) thì mức tăng +2% này chưa có ý nghĩa thống kê trên 25 câu nên chưa cần bật mặc định cho mọi truy vấn đơn giản. Ngược lại, `wiki` (84%, tốn $0.0907 index) và `graph` (94%, tốn $0.1585 index và $0.0012/câu) làm mất chi tiết hoặc tăng chi phí truy vấn gấp 2,4 lần mà không cải thiện được độ chính xác tổng thể."*

