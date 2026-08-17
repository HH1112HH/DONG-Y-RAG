# DONG-Y-RAG 🏥

Chatbot **Y học Cổ truyền (Đông y) Việt Nam** — RAG (Retrieval-Augmented Generation) chạy 100% local trên laptop, cho phép sinh viên y và bệnh nhân tra cứu bài thuốc dân gian, cây thuốc và cách chữa bệnh cổ truyền.

> Stack: **Ollama Granite 4.1 (3B)** + **BGE-M3 fine-tuned LoRA** + **FAISS + BM25 hybrid** + **Streamlit**

---

## 🎯 Tính năng

- Trả lời tự nhiên bằng tiếng Việt về cây thuốc, bài thuốc, cách dùng theo **bộ sách YHCT đã OCR**
- **Truy xuất hybrid**: vector (BGE-M3 fine-tuned) + từ khóa (BM25) kết hợp **RRF** — bắt chính xác tên thuốc/tên bệnh hiếm gặp
- Lọc chunk rác (mục lục, danh mục) + ngưỡng tương đồng `SCORE_MIN=0.30` chống ảo giác
- Trích dẫn nguồn: mỗi câu trả lời hiển thị **Top-K chunk** kèm điểm tương đồng
- Memory hội thoại: theo dõi câu hỏi cũ, câu trả lời ngắn ("đưa tôi thêm cách dùng đi") vẫn giữ đúng chủ đề
- Bộ nhớ đệm thân thiện với GPU 6GB (RTX 3050)

---

## 🧠 Kiến trúc

```
PDF sách YHCT ──► OCR (Gemini) ──► JSON sửa lỗi ──► Semantic chunking (2726 chunks)
                                                          │
                    queries_generated.json (LLM sinh 534 cặp Q-A)
                                                          │
                     BGE-M3 + LoRA fine-tune (Kaggle T4, P@1=0.68)
                                                          │
                    FAISS IndexFlatIP + BM25 ──► RRF ──► Context
                                                          │
                    Granite 4.1:3b (Ollama) ──► Câu trả lời + trích dẫn
```

**Số liệu hiện tại** (25 câu test tiếng Việt):
| Model embedding | P@1 | P@5 | MRR |
|---|---|---|---|
| BGE-M3 (base) | 48% | 76% | 0.613 |
| BGE-M3 + LoRA (v8) | **68%** | **84%** | **0.74** |

LoRA: r=8, alpha=16, dropout=0.05, MNRL, lr=2e-4, 3 epochs (early stop), 297 cặp train.

---

## 📁 Cấu trúc thư mục

```
DONG-Y-RAG/
├── app_chatbot.py              # ⭐ Chatbot Streamlit (chạy chính)
├── Finetune_BGE_M3.ipynb       # Notebook LoRA chạy trên Kaggle
├── finetune_embedding.py       # Sinh câu hỏi train bằng Granite (resume .partial)
├── rebuild_chunks.py           # PDF JSON -> 2726 chunks ngữ nghĩa
├── rebuild_index_finetuned.py  # Encode finetuned + dựng my_faiss_lora.index
├── rebuild_index_bgem3.py      # (cũ) Index bge-m3 base — cần tải lại model
├── pdf_3tier_error_handler.py  # OCR 3 lớp (Gemini -> GPT -> local)
├── data_repair_v2.py           # Sửa lỗi OCR theo overrides
├── data_repair.py / rerank_eval.py / compare_models.py / _run_eval.py
│                               # Tiện ích đánh giá (A/B, charts)
├── HUONG_DAN_DU_AN.txt         # Hướng dẫn chi tiết toàn bộ dự án (tiếng Việt)
└── requirements.txt
```

> ⚠️ **Repo không chứa data/model** (xem [Bảo mật](#-bảo-mật)). `Saved_Model/`, `data/`, `Book/`, `Databook*/`, `Patient_Logs/` phải tự chuẩn bị — hướng dẫn dưới đây.

---

## 🚀 Cài đặt & Chạy

### Yêu cầu
- Windows/Linux, RAM ≥ 12GB (khuyến nghị), GPU NVIDIA ≥ 6GB VRAM (tùy chọn, CPU vẫn chạy được)
- [Ollama](https://ollama.com) đã cài
- Python 3.10+

### 1. Cài dependencies
```bash
pip install -r requirements.txt
ollama pull granite4.1:3b
```

### 2. Chuẩn bị data (2 cách)

**Cách A — Tải từ Kaggle (nhanh nhất):** liên hệ chủ repo (huang1112) để được chia sẻ quyền xem dataset `huang1112/final-project-data` + kernel `huang1112/finetune-bge-m3-lora-fixed`, sau đó tải `Saved_Model/` về thư mục gốc:
- `chunks.pkl`, `chunks_meta.pkl` (2726 chunks)
- `finetuned_baai-bge-m3-lora/` (model merged, fp16)
- `my_faiss_lora.index`, `finetuned-bge-m3-lora.npy`, `metrics_lora.json`

**Cách B — Tự dựng lại từ đầu** (không cần chia sẻ):
```bash
# 1) OCR sách -> Databook_fixed/*.json (tự chuẩn bị PDF trong Book/)
python pdf_3tier_error_handler.py          # cần $env:GEMINI_API_KEY
python data_repair_v2.py

# 2) Semantic chunking
python rebuild_chunks.py                   # -> Saved_Model/chunks.pkl

# 3) Sinh câu hỏi train (Granite)
python finetune_embedding.py --gen-only    # -> data/queries_generated.json

# 4) Fine-tune LoRA — chạy Finetune_BGE_M3.ipynb trên Kaggle T4 (free)
#    (sửa HUANG1112/... dataset + kernel cho đúng tài khoản của bạn)

# 5) Dựng index bằng model finetuned
python rebuild_index_finetuned.py          # -> my_faiss_lora.index
```

### 3. Chạy chatbot
```bash
streamlit run app_chatbot.py
```
Mở **http://localhost:8501**.

---

## 🛠️ Cách dùng app

- Nhập câu hỏi tiếng Việt: *"Cây thuốc nào chữa lở ghẻ?"*, *"Tôi bị ho có đờm thì uống gì?"*
- Bot chào hỏi, hỏi rõ triệu chứng khi thiếu thông tin; trả lời ngắn ("đưa tôi thêm cách dùng đi") vẫn bám chủ đề cũ
- Mở **📚 Nguồn tham khảo** để xem Top-K chunk đã dùng + điểm tương đồng
- Sidebar: chọn Top-K (mặc định 3 — model nhỏ dễ lạc nếu cho quá nhiều context), nút **Xóa lịch sử hội thoại**

---

## 🔐 Bảo mật

- Repo **public**, chỉ chứa mã nguồn. **Tuyệt đối không commit**: `Saved_Model/`, `data/`, sách gốc, file `.pkl`/`.npy` (đã nằm trong `.gitignore`)
- Mọi API key (Gemini, HuggingFace, Kaggle) **không có trong repo** — dùng biến môi trường:
  ```powershell
  $env:GEMINI_API_KEY = "..."
  $env:HF_TOKEN = "..."
  $env:KAGGLE_API_TOKEN = "KGAT_..."   # token Kaggle mới, không dùng kaggle.json
  ```
- Kaggle dataset/kernel dùng cho fine-tune là **private** — không public

---

## 📌 Ghi chú kỹ thuật

- **Đồng bộ model-index**: index LoRA phải đi kèm đúng model finetuned, không trộn với base BGE-M3 (`rebuild_index_bgem3.py` cần tải lại base nếu muốn dùng)
- **Ngưỡng chống ảo giác**: `SCORE_MIN=0.30` trong `retrieve()` loại chunk nhiễu; lọc mục lục/danh mục khỏi BM25
- **Kaggle API**: gọi bằng `python -m kaggle ...` + `PYTHONIOENCODING=utf-8` (tránh lỗi charmap)
- Laptop 6GB VRAM: fine-tune chạy trên **Kaggle T4 free** (13 phút/3 epochs), local chỉ encode + RAG

---

## 🗺️ Lộ trình (đã làm / có thể làm tiếp)

- [x] OCR + sửa lỗi 3 đầu sách YHCT
- [x] Semantic chunking 2726 chunks (1 vị thuốc = 1 chunk)
- [x] Sinh 534 cặp Q-A train bằng Granite 4.1
- [x] LoRA fine-tune BGE-M3 trên Kaggle (P@1 0.48 → 0.68)
- [x] Hybrid FAISS + BM25 (RRF) + lọc rác
- [x] Chatbot Streamlit + memory + trích dẫn
- [ ] Reranker (bge-reranker-v2-m3) tùy chọn để tăng P@1
- [ ] Deploy HF Spaces (T4) để gọi từ xa qua URL

---

*Dự án cá nhân phục vụ học tập. Thông tin chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ.*
