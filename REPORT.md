# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên** Trịnh Minh Đức · **MSSV** 2A202604078  
**Cấu hình** OpenAI `gpt-4.1` (trả lời, trích triple, biên dịch wiki và chấm điểm), `gpt-4.1-mini` (điều khiển truy hồi và tạo ghi chú), BM25. **20/20 test offline đạt.**

## 0. Đọc repo

Các hệ thống dùng cùng 25 câu, model trả lời và tiêu chí chấm. Các hệ có truy hồi dùng chung `generate()` và prompt trả lời. Closed-book dùng prompt riêng để đo baseline không truy hồi. `Usage` lưu số liệu riêng cho từng thread. Khi worker kết thúc, `imap()` gộp token và thời gian vào thread cha dưới khóa. Cache phát lại số token và thời gian gốc. [Mã bộ đếm](kb/llm.py)

Metadata lưu `url`, `title`, `section`, `prev/next`, `links`, `symbols`. Slug lấy từ tên tệp. Agentic `follow_links` dùng `links` và `next`. Graph tạo `IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS`, `MEMBER_OF` từ metadata. Wiki dùng `section` để so các bản trùng khác nhóm. Chunk dùng `title` làm gốc breadcrumb. [Bộ đọc corpus](kb/crawl.py)

Bộ đề có 13 single-hop, 4 multi-hop, 3 cross-component, 2 aggregation, 2 unanswerable và 1 conflict. Dự đoán trước chạy là Flat sẽ mạnh với tên API cụ thể, dễ bỏ sót nguồn ở câu nhiều bước và dễ chọn một phía ở câu mâu thuẫn. [Bộ câu hỏi](data/questions.json)

## 1. Khám phá corpus

**110 trang, 443.612 ký tự.** Dài nhất là `graph-nexus-timeline-js-api` (41.246 ký tự), ngắn nhất là `examples-teammessages` (105). Có 19 cặp đạt cosine tần suất từ ≥ 0,90, trong đó 16 cặp khác section. Top symbol theo số trang liên kết là `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8). Tổng cộng 266 symbol trên 34 trang có liên kết API. [Script thống kê](tools/explore_corpus.py)

| Section | Trang | Section | Trang | Section | Trang |
|---|---:|---|---:|---|---:|
| timeline-js | 24 | timeline-react | 21 | examples | 13 |
| features | 12 | installing | 10 | basics | 8 |
| best-practices | 7 | integrations | 6 | about | 5 |
| graph-nexus | 3 | site | 1 | | |

Các bản Timeline JS và React gần trùng có thể chiếm nhiều vị trí trong top-k. Ở **q14**, cần nhận ra trang React dẫn sang hướng dẫn migration của JS. “Map mode” xuất hiện ở 16 trang thuộc 7 section. **q10** cần thông tin về cả map mode lẫn 3D View. Với PDF, các trang liên quan đưa ra yêu cầu phụ thuộc mâu thuẫn (**q11**).

## 2. Chunking, BM25, RRF và Flat RAG

Số trang gold duy nhất tìm được trong top 6 chunk, dùng cùng BM25 cho cả hai cách chia.

| Câu | Trang cần tìm | Fixed | Heading |
|---|---|---:|---:|
| q01 | WebGL | 1/1 | 1/1 |
| q04 | Combos và Layout Basics | 2/2 | 2/2 |
| q11 | PDF Export, Security và Third-party Libraries | 2/3 | 3/3 |
| q13 | Timeline JS Migration | 1/1 | 1/1 |
| q18 | Deprecation Process và Upgrading | 1/2 | 1/2 |

Trên 23 câu có gold, Heading tìm đủ ở **20/23** câu, Fixed ở **19/23**. Recall trung bình lần lượt là **93,5%** và **92,0%**. Breadcrumb đưa tên trang và mục vào mỗi đoạn, giúp BM25 nhận ra chủ đề của đoạn ngắn. Tokenizer giữ tên định danh đầy đủ và tách `setMapMode` thành `set`, `map`, `mode`, giúp khớp cả tên API lẫn diễn đạt tự nhiên. RRF dùng để hợp nhất thứ hạng BM25 và embedding khi bật embedding. [Chunking](kb/chunking.py) · [Retriever](kb/retriever.py)

## 3. Agentic retrieval

| Trace | Bước | Hành động | Dừng vì |
|---|---:|---|---|
| q01, benchmark | 1 | `answer` | Judge thấy đủ bằng chứng |
| Câu tự đặt về React Migration | 2 | `follow_links → answer` | Công cụ thêm một mục bằng chứng. Judge xác nhận đã đủ hai slug |
| q24, benchmark | 4 | `search → search → search → search` | Lượt cuối thêm 0 bằng chứng, hết ngân sách 4 lượt. Generator từ chối trả lời |

Cả 25 trace benchmark được phát lại từ cache. Judge chọn `follow_links` **0 lần** trong bộ đề. Câu bổ sung yêu cầu kiểm tra liên kết đến hướng dẫn Migration bản JavaScript và mục **Next** của trang React Migration. Lần chạy thật với judge `gpt-4.1-mini` ghi lại hai bước sau. [Vòng lặp](kb/agentic_rag.py)

```text
1. follow_links(graph-nexus-timeline-react-migration)  sufficient=false  added=1
2. answer()                                           sufficient=true   added=0
```

Câu trả lời xác định liên kết trực tiếp là `graph-nexus-timeline-js-migration` và trang tiếp theo là `graph-nexus-timeline-react-architecture`. Cả hai khớp metadata gốc. Câu thử dùng 2 lượt gọi judge và 1 lượt gọi generator. [React Migration](data/raw/graph-nexus-timeline-react-migration.md)

Trung bình Agentic dùng **2,2** lượt gọi so với **1,0** của Flat, thêm **845 token vào** và **98 token ra** mỗi câu. Thời gian tăng từ **1,23 s** lên **3,24 s**. [Benchmark](out/benchmark.md)

## 4. Compiled wiki

Wiki biên dịch **22 chủ đề** và lọc **16 bản gần trùng khác section** bằng Jaccard trên shingle 5 từ. Xếp facts ngoài chủ đề bằng độ khớp với từng fact thành viên và mức liên quan đến chủ đề giúp đưa cả hai nguồn về PDF vào cùng bài. [Mã biên dịch](kb/compile_wiki.py)

> CONFLICT: "PDF export has no external dependencies–built-in writer" [[graph-nexus-features-pdf-export]] vs "PDFKit (and optionally SVG-to-PDFKit) must be added for PDF export, not bundled by default" [[graph-nexus-about-security], [graph-nexus-integrations-third-party-libraries]].

Đối chiếu nguồn gốc xác nhận PDF Export nói trình ghi PDF được tích hợp sẵn, còn Security và Third-party Libraries nói tính năng dùng PDFKit. Chi phí index **0,4604 USD** cho **132 lượt gọi** đã tính **110 lượt ghi chú** (109 ghi chú từ OpenRouter và 1 từ OpenAI, cùng model `gpt-4.1-mini`) và **22 lượt biên dịch chủ đề**. Tổng cộng **201.014 token vào / 55.077 token ra**. [PDF Export](data/raw/graph-nexus-features-pdf-export.md#dependencies) · [Security](data/raw/graph-nexus-about-security.md) · [Third-party Libraries](data/raw/graph-nexus-integrations-third-party-libraries.md) · [Chi phí index](out/index_costs.json)

## 5. Knowledge graph

**1.291 node, 4.789 cạnh.** Node theo loại gồm Symbol 266, Value 228, Option 194, Feature 188, Page 110, Method 84, Component 70, Library 65, Event 37, Mode 27, Section 11 và Object 11. [Số liệu graph](out/index_costs.json)

| Lớp | Tổng cạnh | Quan hệ và số lượng |
|---|---:|---|
| Deterministic | 1.242 | MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95 |
| LLM | 1.171 | REQUIRES 319, CONFIGURED_BY 315, PART_OF 259, DEFAULT_IS 118, ALTERNATIVE_TO 76, INCOMPATIBLE_WITH 58, REPLACED_BY 17, IGNORES 9 |
| Derived | 2.376 | MENTIONED_IN 1.478, RELATED 898 |

Trong **1.205 triple đề xuất** từ cache, loại **24 (1,99%)** vì quan hệ ngoài ontology, **9 (0,75%)** vì evidence và **1 (0,08%)** vì cấu trúc. Ba triple hữu ích là `3D view → INCOMPATIBLE_WITH → map mode` (q10), `WebGL → REQUIRES → hardware acceleration` và `PDF export → REQUIRES → PDFKit` (một phía của q11). Triple `PDF export → REQUIRES → SVG-to-PDFKit` đã lọt qua vì trích dẫn có thật, nhưng từ “optionally” trong chính trích dẫn cho thấy plugin là tùy chọn. Bộ lọc kiểm tra nguồn của câu trích và từ vựng quan hệ. [Trích triple](kb/graph_build.py) · [3D View](data/raw/graph-nexus-features-3d-view.md) · [WebGL](data/raw/graph-nexus-integrations-webgl.md) · [Security](data/raw/graph-nexus-about-security.md)

## 6. GraphRAG

q11 mở rộng đến **63 node trang** và đưa **15 nguồn** vào ngữ cảnh. Sáu đoạn được lấy từ Security, PDF Export, Third-party Libraries, Timeline JS Export, Graph Nexus và Architecture. Top 6 của Flat lấy cùng năm trang đầu mối, thay Timeline JS Export bằng Chart Export. Cả hai có đủ **3/3 trang gold** và cùng đạt **0,5**.

Khi bỏ hub cut-off, subgraph tăng từ **266 lên 551 node** và **552 lên 1.576 cạnh**. Sau khi xếp hạng và giới hạn số fact, ngữ cảnh q11 vẫn giống hệt (**2.307 token ước tính**). Phát lại cache cho cùng câu trả lời và điểm **0,5**. [Mở rộng và xếp hạng](kb/graph_rag.py) · [Điểm q11](out/benchmark.md)

## 7. Benchmark

**150/150 lượt hoàn tất.** Chi phí/câu bỏ phần judge. [Kết quả gốc](out/benchmark.md)

| Hệ thống | Accuracy | Recall | Giây | Lượt gọi | Token vào / ra | USD/câu | Lỗi |
|---|---:|---:|---:|---:|---:|---:|---:|
| closed_book | 34% | 0% | 1,53 | 1,0 | 52 / 74 | 0,0007 | 0 |
| flat | 94% | 93,5% | 1,23 | 1,0 | 1.000 / 63 | 0,0025 | 0 |
| agentic | 96% | 92,0% | 3,24 | 2,2 | 1.844 / 161 | 0,0026 | 0 |
| wiki | 78% | 98,6% | 1,51 | 1,0 | 2.065 / 71 | 0,0047 | 0 |
| graph | 84% | 87,0% | 1,56 | 1,0 | 2.415 / 58 | 0,0053 | 0 |
| hybrid | 86% | 95,7% | 1,32 | 1,0 | 2.477 / 59 | 0,0054 | 0 |

Theo điểm judge, Agentic đứng đầu single-hop (100%, q02 đạt 1 so với Flat 0,5). Flat, Agentic và Hybrid đồng hạng multi-hop (100%). Flat, Agentic và Wiki đồng hạng cross-component (100%). Wiki đứng đầu conflict (q11 đạt 1) và Graph đứng đầu aggregation (100%, xem ngoại lệ q07 dưới đây). Cả năm hệ truy hồi cùng đạt 100% ở unanswerable. Dự đoán Flat hụt ở multi-hop và cross-component không xảy ra trên mẫu này. [Bảng điểm theo loại](out/benchmark.md#accuracy-by-question-type)

**Recall và điểm trả lời.** Wiki có recall 98,6% nhưng accuracy 78%. Ở q21, ngữ cảnh trích trang WebGL nhưng cả sáu chunk wiki đều thiếu tên ngôn ngữ trong danh sách gold. Generator từ chối trả lời. q11 của Flat cũng đủ trang gold nhưng chỉ trả lời theo phía yêu cầu PDFKit. [WebGL](data/raw/graph-nexus-integrations-webgl.md) · [Điểm từng câu](out/benchmark.md#per-question-scores)

**Hòa vốn so với Flat.** Dùng công thức giá index / (giá Flat mỗi câu − giá hệ kia mỗi câu). Wiki tốn 0,4604 USD để index và 0,00470 USD/câu. Graph tốn 0,9276 USD để index và 0,00529 USD/câu. Flat tốn 0,00250 USD/câu. Mỗi câu làm chênh lệch chi phí tăng, nên cả hai không có điểm hòa vốn với cấu hình này. [Chi phí gốc](out/index_costs.json)

**Đối chiếu thủ công 5 câu theo thang 0 / 0,5 / 1.** Chọn có chủ đích các trường hợp đủ, thiếu hoặc mâu thuẫn. Dùng nguồn gốc và tiêu chí của bộ đề để chấm lại.

| Câu · hệ thống | Judge | Đối chiếu | Bằng chứng |
|---|---:|---:|---|
| q03 · graph | 0 | 0 | Nguồn nêu Organic là layout mặc định và force-directed, câu trả lời từ chối. [Layout Basics](data/raw/graph-nexus-basics-layout-basics.md#organic) |
| q07 · graph | 1 | 0,5 | Nêu đúng PageRank và eigencentrality, thiếu Betweenness. [Graph Centrality](data/raw/graph-nexus-features-graph-centrality.md#betweenness) |
| q11 · wiki | 1 | 0,5 | Nêu hai phía, rồi tự thêm phân biệt PDF cơ bản và nâng cao. [PDF Export](data/raw/graph-nexus-features-pdf-export.md#dependencies) · [Security](data/raw/graph-nexus-about-security.md) |
| q14 · hybrid | 0 | 0 | Nguồn React xác nhận mọi thay đổi giống hệt bản JS, câu trả lời từ chối. [React Migration](data/raw/graph-nexus-timeline-react-migration.md) |
| q24 · agentic | 1 | 1 | Từ chối hợp lệ vì corpus không cung cấp giá theo seat. [Bộ câu hỏi](data/questions.json) |

Đồng ý **3/5**. Hai điểm lệch cho thấy judge có thể bỏ qua chi tiết còn thiếu hoặc suy diễn trong một câu trả lời trôi chảy.

**Bootstrap theo cặp.** Lấy mẫu lại 25 câu có hoàn lại 1.000 lần (seed 17). Agentic hơn Flat **2 điểm %**, khoảng phân vị 95% **[0, +6]**. Hai hệ hòa 24 câu và Agentic chỉ hơn ở **q02** (1 so với 0,5). Mọi mẫu bootstrap đều có hiệu ≥ 0. Mẫu bỏ qua q02 có hiệu đúng bằng 0, nên cận dưới bằng 0. Lợi thế quan sát được phụ thuộc vào một câu. Graph − Flat là **−10 điểm %**, khoảng **[−24, +4]**, vẫn chứa 0. [Điểm từng câu](out/benchmark.md#per-question-scores)

### Giới hạn

Benchmark có **25 câu** và dùng một lượt đo cuối cho mỗi cặp câu–hệ thống. Judge và generator cùng dùng **`gpt-4.1`**, nên judge có thể ưu tiên cách diễn đạt quen thuộc. Năm câu chấm tay được chọn có chủ đích, thiên về ca khó. Tỷ lệ **3/5** chỉ mô tả mẫu này. Chi phí dùng giá niêm yết đã đặt trong `.env` tại lúc chạy, tính bằng USD mỗi triệu token vào/ra. `gpt-4.1` là **2/8** và `gpt-4.1-mini` là **0,40/1,60**. [Giá GPT‑4.1](https://developers.openai.com/api/docs/models/gpt-4.1) · [Giá GPT‑4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini)

## 8. Khuyến nghị

Với tài liệu SDK của công ty, ưu tiên Flat RAG dùng Heading BM25 cho câu hỏi API thường gặp. Lần chạy này cho 94% với 1,23 giây/câu, trong khi lợi thế 2 điểm % của Agentic còn bất định. Có thể bật Agentic khi bằng chứng thiếu và dùng wiki ở chủ đề cần rà soát mâu thuẫn như PDF. Với các câu ảnh hưởng quyết định kỹ thuật, nên kiểm tra dẫn chứng gốc và dùng người chấm độc lập trên mẫu lớn hơn.
