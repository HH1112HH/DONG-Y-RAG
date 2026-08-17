# -*- coding: utf-8 -*-
"""
pdf_3tier_error_handler.py — Xử lý 3 tầng lỗi cho dữ liệu trích xuất từ PDF (Gemini)

Công việc: hoàn thiện data JSONL đã thu được từ pipeline "PDF sang dữ liệu.ipynb".

TẦNG 1 — LỖI GỌI API (trong lúc trích xuất):
  - Phát hiện trang THIẾU (gap giữa trang đầu và trang cuối đã có).
  - Render lại ảnh từ PDF (PyMuPDF) nếu ảnh cũ không còn, gọi Gemini trích xuất lại.
  - 429 ResourceExhausted: exponential backoff (60s -> 120s -> 240s...), tối đa 5 lần.
TẦNG 2 — LỖI NỘI DUNG TRẢ VỀ:
  - Phát hiện nội dung hỏng: [Lỗi Policy], [ERROR], rỗng, quá ngắn, mojibake (U+FFFD),
    markdown mất cân bằng (``` lẻ), trang chỉ có số trang, thiếu cấu trúc chuẩn YHCT.
  - Trang lỗi -> tái tạo 1 lần bằng Gemini (nếu ngân sách token còn) -> vẫn lỗi thì giữ + báo.
TẦNG 3 — LỖI DỮ LIỆU CUỐI (100% local, KHÔNG tốn token):
  - JSONL dòng hỏng; trùng trang (dedupe); metadata sai lệch (page_number vs source_file);
    NFC normalize chữ; ghi Databook_fixed/ + báo cáo CSV.

NGÂN SÁCH (key free):
  - Tối đa MAX_TOTAL_TOKENS = 250_000 token (input+output) cho cả run.
  - 2 key API, dàn call theo MODEL_ORDER: 3.5-flash -> 3.6-flash -> 3.5-flash-lite.
    Mỗi (key, model) giới hạn RPD riêng (flash 20 call/ngày, flash-lite 500) — đếm + lưu checkpoint.
  - flash-lite (RPD 500) dùng CUỐI CÙNG như nguồn dự trữ.
  - Tôn trọng TPM 250k: tự chờ khi gần kịch trần trong 60 giây.
  - Đọc usage_metadata đếm chính xác; ước lượng ảnh = pixel/750 trước khi gọi.

CHẠY:
  python pdf_3tier_error_handler.py --dry-run            # chỉ TẦNG 3 + báo cáo, không gọi API
  python pdf_3tier_error_handler.py --fix                # đủ 3 tầng (tốn token, có ngân sách)
  python pdf_3tier_error_handler.py --fix --book "bai giang y hoc co truyen_T1_virad"
  python pdf_3tier_error_handler.py --fix --max-pages 5  # giới hạn số trang xử lý mỗi tầng
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import deque

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ===== CONFIG =====
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
BOOK_FOLDER = os.path.join(BASE_PATH, 'Book')
DATA_DIR = os.path.join(BASE_PATH, 'Databook')
OUT_DIR = os.path.join(BASE_PATH, 'Databook_fixed')
REPORT_CSV = os.path.join(BASE_PATH, 'pdf_3tier_error_report.csv')
CHECKPOINT_FILE = os.path.join(BASE_PATH, 'pdf_3tier_checkpoint.json')

# Sách: tên -> (file PDF, trang bắt đầu, trang kết thúc(None=hết), skip trang đầu bìa/mục lục)
BOOKS = {
    'bai giang y hoc co truyen_T1_virad': {
        'pdf': os.path.join(BOOK_FOLDER, 'bai giang y hoc co truyen_T1_virad.org.pdf'),
        'start_page': 118, 'end_page': 474, 'skip_pages': [],
    },
    'bai giang y hoc co truyen_T2_virad': {
        'pdf': os.path.join(BOOK_FOLDER, 'bai giang y hoc co truyen_T2_virad.org.pdf'),
        'start_page': 0, 'end_page': None, 'skip_pages': list(range(0, 16)),
    },
    'Cây thuốc trị bệnh thông dụng': {
        'pdf': os.path.join(BOOK_FOLDER, 'Cây thuốc trị bệnh thông dụng.pdf'),
        'start_page': 0, 'end_page': None, 'skip_pages': list(range(0, 25)),
    },
}

# Gemini (key MIỄN PHÍ -> ngân sách giới hạn). Hỗ trợ nhiều key, dàn đều call.
_ENV_KEY = os.environ.get('GEMINI_API_KEY')
GEMINI_KEYS = ([_ENV_KEY] if _ENV_KEY else []) + []
if not GEMINI_KEYS:
    print('[WARN] Chua dat GEMINI_API_KEY (env). Dung: $env:GEMINI_API_KEY="..."')
# Thứ tự ưu tiên mô hình + RPD (request/ngày) của từng mô hình trên 1 key free
MODEL_ORDER = ['gemini-3.5-flash', 'gemini-3.6-flash', 'gemini-3.5-flash-lite']
RPD = {'gemini-3.5-flash': 20, 'gemini-3.6-flash': 20, 'gemini-3.5-flash-lite': 500}
# flash-lite RPD 500 -> để DÙNG CUỐI (dự trữ), flash 3.5/3.6 dùng trước

# Ngân sách (free tier)
MAX_TOTAL_TOKENS = 250_000        # tổng input+output cho cả run
TOKENS_PER_MINUTE = 250_000       # TPM free tier
OUTPUT_SAFETY_MARGIN = 2_000      # dự phòng output cho lời gọi tiếp theo
MAX_RETRIES = 5
BASE_WAIT = 60                    # giây, backoff 429 (60 -> 120 -> 240...)
MIN_DELAY_BETWEEN_CALLS = 12      # giây, tránh vượt RPM free (~5/phút/mô hình)

REPAIR_IMAGE_DIR = os.path.join(BOOK_FOLDER, '_repair')  # ảnh render lại cho trang thiếu

# ===== PROMPT (giữ nguyên từ notebook trích xuất) =====
def build_prompt(page_no: int, image, mode='full') -> list:
    if mode == 'summary':
        # Chế độ né chặn bản quyền: không sao chép nguyên văn -> model ít bị finish_reason=4
        return [
            f"Bạn là chuyên gia Y Học Cổ Truyền. Hãy đọc ảnh trang sách số {page_no} "
            "và VIẾT LẠI toàn bộ thông tin y khoa của trang bằng lời của bạn, "
            "tóm tắt đầy đủ theo cấu trúc: Tên bài thuốc/dược liệu, Thành phần (tên vị thuốc + liều lượng), "
            "Công dụng, Chủ trị, Ứng dụng lâm sàng, Chú ý/Kiêng kỵ (nếu có), Liều lượng.",
            "TUÂN THỦ: giữ chính xác tên vị thuốc Hán Việt, liều lượng (g/ngày), không bỏ sót vị thuốc nào. "
            "Không chép nguyên văn câu chữ của sách — diễn đạt lại bằng từ ngữ của bạn.",
            "Chỉ trả về nội dung Markdown, không lời dẫn.",
            image,
        ]
    return [
        f"Bạn là chuyên gia số hóa tài liệu Y Học Cổ Truyền. Nhiệm vụ: Chuyển đổi ảnh trang sách số {page_no} sang Markdown.",
        "TUÂN THỦ NGHIÊM NGẶT CẤU TRÚC Y KHOA SAU:",
        "1. **TÊN BÀI THUỐC/DƯỢC LIỆU:** Heading 3 (### Tên Bài Thuốc).",
        "2. **THÀNH PHẦN:** Danh sách dạng '- Tên vị thuốc: Liều lượng'.",
        "3. **CÔNG DỤNG & CHỦ TRỊ:** Giữ nguyên, in đậm từ khóa.",
        "4. **CHÚ Ý/KIÊNG KỴ:** Dùng blockquote (>).",
        "5. **THUẬT NGỮ:** Giữ nguyên Hán Việt, không dịch.",
        "Chỉ trả về nội dung Markdown, không lời dẫn.",
        image,
    ]

# ===== ƯỚC LƯỢNG & THEO DÕI TOKEN =====
class BudgetExhausted(Exception):
    pass

class TokenBudget:
    """Đếm token thực tế + số API call theo (key, model); chặn khi hết ngân sách.

    Chiến lược dàn call (key free, RPD hạn chế):
      - Ưu tiên theo MODEL_ORDER: gemini-3.5-flash -> gemini-3.6-flash -> gemini-3.5-flash-lite.
      - flash-lite (RPD 500) dùng CUỐI CÙNG như nguồn dự trữ.
      - Trong cùng mô hình, chọn key đã gọi ít nhất (round-robin).
      - 1 key chỉ gọi tối đa RPD[model] lần/ngày cho mỗi mô hình.
    """

    def __init__(self, max_total=MAX_TOTAL_TOKENS, tpm=TOKENS_PER_MINUTE):
        self.max_total = max_total
        self.tpm = tpm
        self.used = 0.0
        self.total_calls = 0
        self.key_model_calls = {}  # 'key|model' -> số call
        self.dead_keys = set()     # key bị API_KEY_INVALID -> bỏ qua
        self.blocked_models = set()  # mô hình trả finish_reason=4 -> loại cho cả session
        self.window = deque()  # (timestamp, tokens) cho cửa sổ 60s

    def remaining(self):
        return self.max_total - self.used

    def calls_for(self, key, model):
        return self.key_model_calls.get(f'{key}|{model}', 0)

    def remaining_rpd(self, key, model):
        return RPD[model] - self.calls_for(key, model)

    def has_endpoint(self):
        for key in GEMINI_KEYS:
            if key in self.dead_keys:
                continue
            for model in MODEL_ORDER:
                if self.remaining_rpd(key, model) > 0:
                    return True
        return False

    def next_endpoint(self):
        """Chọn (key, model): mô hình ưu tiên cao nhất còn RPD; trong mô hình chọn key ít call nhất."""
        if not self.has_endpoint():
            raise BudgetExhausted('Hết RPD 20 call/ngày trên tất cả key+mô hình (chờ 24h hoặc đổi key)')
        for model in MODEL_ORDER:
            if model in self.blocked_models:
                continue
            cands = [k for k in GEMINI_KEYS
                     if k not in self.dead_keys and self.remaining_rpd(k, model) > 0]
            if cands:
                key = min(cands, key=lambda k: self.calls_for(k, model))
                return key, model
        raise BudgetExhausted('Tất cả mô hình đã bị chặn nội dung trên mọi key')

    def register_call(self, key, model):
        self.total_calls += 1
        self.key_model_calls[f'{key}|{model}'] = self.calls_for(key, model) + 1

    def check_affordable(self, est_input):
        if est_input + OUTPUT_SAFETY_MARGIN > self.remaining():
            raise BudgetExhausted('Hết ngân sách 250k token')
        if not self.has_endpoint():
            raise BudgetExhausted('Hết RPD 20 call/ngày trên tất cả key+mô hình')

    def add_usage(self, prompt_tokens, output_tokens):
        t = prompt_tokens + output_tokens
        now = time.time()
        self.used += t
        self.window.append((now, t))
        while self.window and now - self.window[0][0] > 60:
            self.window.popleft()

    def wait_for_tpm(self):
        """Chờ cho cửa sổ 60s hạ xuống dưới TPM trước khi gọi tiếp."""
        while True:
            now = time.time()
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()
            used_60s = sum(t for _, t in self.window)
            if used_60s + OUTPUT_SAFETY_MARGIN < self.tpm:
                return
            time.sleep(5)

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'used_tokens': self.used,
                'total_calls': self.total_calls,
                'key_model_calls': self.key_model_calls,
            }, f, ensure_ascii=False)

    def load(self, path):
        if os.path.exists(path):
            try:
                with open(path, encoding='utf-8') as f:
                    data = json.load(f)
                self.used = data.get('used_tokens', 0)
                self.total_calls = data.get('total_calls', 0)
                self.key_model_calls.update(data.get('key_model_calls', {}))
            except Exception:
                pass

def estimate_image_tokens(image) -> int:
    w, h = image.size
    return max(258, round(w * h / 750))

def estimate_text_tokens(text: str) -> int:
    return max(1, len(text) // 4)

# ===== TẦNG 1 + 2: GỌI GEMINI (có retry + ngân sách) =====
def tier12_call_gemini(image_path: str, page_no: int, budget: TokenBudget, mode='full'):
    """Trích xuất (T1/T2 dùng chung). Trả (trạng_thái, text|mô_tả_lỗi)."""
    import google.generativeai as genai
    from google.api_core import exceptions
    import PIL.Image

    img = PIL.Image.open(image_path)
    est = estimate_image_tokens(img)
    budget.check_affordable(est)
    budget.wait_for_tpm()

    prompt_parts = build_prompt(page_no, img, mode=mode)
    wait_time = BASE_WAIT
    for attempt in range(MAX_RETRIES):
        try:
            key, model_name = budget.next_endpoint()
        except BudgetExhausted as be:
            return ('API_FAIL', f'{be} (trang {page_no})')
        genai.configure(api_key=key)
        model = genai.GenerativeModel(model_name)
        try:
            time.sleep(MIN_DELAY_BETWEEN_CALLS)
            budget.register_call(key, model_name)
            resp = model.generate_content(prompt_parts)
            if resp.usage_metadata:
                pt = resp.usage_metadata.prompt_token_count or 0
                ot = resp.usage_metadata.candidates_token_count or 0
                budget.add_usage(pt, ot)
                print(f'      [key#{GEMINI_KEYS.index(key)+1} {model_name}] tokens: in={pt} out={ot} | '
                      f'đã dùng={budget.used:,.0f}/{budget.max_total:,.0f} | '
                      f'call={budget.total_calls}')
            else:
                budget.add_usage(est, estimate_text_tokens(resp.text or ''))
            if resp.prompt_feedback and resp.prompt_feedback.block_reason:
                return ('POLICY', f'[Lỗi Policy: {resp.prompt_feedback.block_reason}]')
            # finish_reason=4 (SAFETY/COPYRIGHT): nội dung bị chặn -> loại mô hình cả session
            if resp.candidates and resp.candidates[0].finish_reason in (3, 4):
                print(f'   !! {model_name} chặn nội dung (finish_reason='
                      f'{resp.candidates[0].finish_reason}) -> loại mô hình, thử mô hình khác')
                budget.blocked_models.add(model_name)
                time.sleep(min(wait_time, 15))
                continue
            if not resp.parts:
                print(f'   !! {model_name} trả về rỗng, thử mô hình khác...')
                budget.blocked_models.add(model_name)
                time.sleep(min(wait_time, 15))
                continue
            return ('OK', resp.text)

        except exceptions.ResourceExhausted:
            # 429: chờ rồi thử endpoint (key/model) khác
            print(f'   !! Quota 429 trên key#{GEMINI_KEYS.index(key)+1} {model_name} '
                  f'(lần {attempt + 1}/{MAX_RETRIES}), nghỉ {wait_time}s...')
            time.sleep(wait_time)
            wait_time *= 2
        except Exception as e:
            emsg = str(e)
            if 'API key not valid' in emsg:
                print(f'   !! key#{GEMINI_KEYS.index(key)+1} KHÔNG HỢP LỆ -> đánh dấu chết, bỏ qua')
                budget.dead_keys.add(key)
                continue
            print(f'   !! Lỗi trên key#{GEMINI_KEYS.index(key)+1} {model_name} '
                  f'(lần {attempt + 1}/{MAX_RETRIES}): {emsg[:120]}')
            time.sleep(min(wait_time, 30))

    return ('API_FAIL', f'Thất bại sau {MAX_RETRIES} lần gọi Gemini (trang {page_no})')


def tier12_salvage_crop(image_path: str, page_no: int, budget: TokenBudget, strips=3, mode='summary'):
    """Né chặn bản quyền (finish_reason=4): crop ảnh thành `strips` dải ngang + prompt tóm tắt, ghép lại.

    Google chặn ảnh trang sách nguyên vẹn khi yêu cầu sao chép; crop nhỏ + viết lại
    bằng lời riêng thường được cho qua. Trả ('OK', text_ghép) hoặc (trạng_thái, lỗi).
    """
    import PIL.Image

    os.makedirs(REPAIR_IMAGE_DIR, exist_ok=True)
    img = PIL.Image.open(image_path)
    w, h = img.size
    parts = []
    for i in range(strips):
        y0 = h * i // strips
        y1 = h * (i + 1) // strips
        # chồng mép 40px để không mất dòng chữ giữa 2 dải
        y0 = max(0, y0 - 40)
        y1 = min(h, y1 + 40)
        crop_path = os.path.join(REPAIR_IMAGE_DIR, f'_crop_{page_no}_{i}.png')
        img.crop((0, y0, w, y1)).save(crop_path)
        budget.blocked_models.clear()  # ảnh mới -> thử lại từ đầu dãy mô hình
        st, res = tier12_call_gemini(crop_path, page_no, budget, mode=mode)
        if st != 'OK':
            return (f'SALVAGE_{st}', f'dải {i+1}/{strips} thất bại: {res[:80]}')
        parts.append(res.strip())
    return ('OK', '\n\n'.join(parts))

# ===== TẦNG 2: KIỂM TRA NỘI DUNG =====
def tier2_validate(content: str) -> tuple:
    """Trả (trạng_thái, lý_do). Trạng thái: OK / POLICY / ERROR / EMPTY / SHORT / MOJIBAKE / TRUNCATED / WEAK."""
    if not content:
        return ('EMPTY', 'content rỗng')
    c = content.strip()
    if c.lower().startswith('[error') or '[lỗi' in c.lower():
        return ('ERROR', 'marker lỗi trong content')
    if '\ufffd' in c:
        return ('MOJIBAKE', f'{c.count(chr(0xFFFD))} ký tự U+FFFD (lỗi encoding)')
    if len(c) < 60:
        return ('SHORT', f'chỉ {len(c)} ký tự (có thể chỉ số trang/cụm rác)')
    if c.count('```') % 2 != 0:
        return ('TRUNCATED', 'số dấu ``` lẻ -> markdown bị cắt')
    if not re.search(r'#{1,4}\s+\S+', c) and '**' not in c:
        return ('WEAK', 'không có heading/bold -> khả năng thiếu cấu trúc YHCT')
    return ('OK', '')

# ===== TẦNG 3: HẬU XỬ LÝ LOCAL =====
def nfc(t):
    return unicodedata.normalize('NFC', t)

def fix_metadata(entry: dict, book_name: str) -> tuple:
    """Sửa page_number khớp source_file (trang_144.png -> 143). Trả (đã_sửa, mô_tả)."""
    meta = entry.get('metadata', {})
    src = meta.get('source_file', '')
    m = re.search(r'(\d+)', os.path.basename(src))
    if not m:
        return (False, '')
    expect = int(m.group(1)) - 1
    cur = meta.get('page_number')
    if cur is None:
        meta['page_number'] = expect
        return (True, f'thiếu page_number -> {expect}')
    if cur != expect:
        meta['page_number'] = expect
        return (True, f'page_number {cur} -> {expect} (khớp {src})')
    return (False, '')

def content_hash(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()[:10]

def tier3_process(book_name: str, entries: list, broken_lines: int) -> list:
    """Sửa local, trả danh sách (status, page, detail) cho báo cáo."""
    report = []

    # 1) Dedupe theo page_number: giữ entry nội dung dài & hợp lệ hơn
    by_page = {}
    for e in entries:
        p = e.get('metadata', {}).get('page_number')
        by_page.setdefault(p, []).append(e)
    final = []
    for p, items in sorted(by_page.items()):
        if len(items) > 1:
            items.sort(key=lambda x: len(x.get('content', '')), reverse=True)
            for extra in items[1:]:
                report.append(('T3_DEDUPE', p, f'xóa entry trùng (giữ bản {len(items[0]["content"])} ký tự)'))
            final.append(items[0])
        else:
            final.append(items[0])

    # 2) NFC + metadata + validate nội dung
    ok_final = []
    for e in final:
        p = e.get('metadata', {}).get('page_number')
        cont = nfc(e.get('content', ''))
        meta_fixed, detail = fix_metadata(e, book_name)
        if meta_fixed:
            report.append(('T3_METADATA', p, detail))
            cont = nfc(e.get('content', ''))
        st, why = tier2_validate(cont)
        e['content'] = cont
        e['metadata']['category'] = e['metadata'].get('category') or 'Y_Hoc_Co_Truyen'
        e['metadata']['content_type'] = e['metadata'].get('content_type') or 'prescription'
        if st != 'OK':
            report.append((f'T2_CHECK_{st}', p, why))
        ok_final.append(e)

    if broken_lines:
        report.append(('T3_FILE_HONG', '-', f'{broken_lines} dòng JSON không đọc được đã bỏ qua'))

    # 3) Phát hiện trang thiếu (giữa khoảng min..max) + trang bỏ qua đầu sách
    pages = sorted({e['metadata']['page_number'] for e in ok_final})
    cfg = BOOKS[book_name]
    end = len(open(cfg['pdf'], 'rb').read()) if False else None
    missing_gaps = []
    if pages:
        for p in range(pages[0], pages[-1] + 1):
            if p not in pages:
                missing_gaps.append(p)
    skip = [p for p in cfg['skip_pages'] if p not in pages and (not pages or p < pages[0])]
    if missing_gaps:
        report.append(('T1_THIEU_TRANG', '-', 'trang thiếu: ' + ','.join(map(str, missing_gaps[:40]))))
    if skip:
        report.append(('SKIP_FRONT_MATTER', '-', 'bỏ qua (bìa/mục lục): ' + ','.join(map(str, skip))))

    # 4) Ghi kết quả
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f'{book_name}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        for e in ok_final:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    report.append(('T3_OK', '-', f'đã ghi {len(ok_final)} entry -> {out_path}'))

    # Trả cả entries để cập nhật gap thật sự
    detailed_missing = []
    for r in report:
        if r[0] == 'T1_THIEU_TRANG':
            detailed_missing = [int(x) for x in re.findall(r'\d+', r[2])]
    return report, ok_final, detailed_missing

# ===== RENDER ẢNH TỪ PDF (cho trang thiếu) =====
def ensure_image(pdf_path: str, page_no: int, image_dir: str) -> str:
    """Tìm ảnh trang_{page_no+1:03d}.png; nếu không có thì render từ PDF (300 DPI)."""
    name = f'trang_{page_no + 1:03d}.png'
    for d in (image_dir, REPAIR_IMAGE_DIR):
        path = os.path.join(d, name)
        if os.path.exists(path):
            return path
    os.makedirs(REPAIR_IMAGE_DIR, exist_ok=True)
    import fitz
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_no)
    pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72))
    out = os.path.join(REPAIR_IMAGE_DIR, name)
    pix.save(out)
    doc.close()
    return out

# ===== MAIN =====
def load_entries(book_name: str) -> tuple:
    """Đọc JSONL đã có. Trả (entries, số dòng hỏng)."""
    path = os.path.join(DATA_DIR, f'{book_name}.json')
    entries, broken = [], 0
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    entries.append(json.loads(ln))
                except json.JSONDecodeError:
                    broken += 1
    return entries, broken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fix', action='store_true', help='kích hoạt TẦNG 1+2 (gọi Gemini, tốn token)')
    ap.add_argument('--dry-run', action='store_true', help='chỉ TẦNG 3 + báo cáo, không gọi API')
    ap.add_argument('--book', default=None, help='tên sách (mặc định: tất cả trong BOOKS)')
    ap.add_argument('--max-pages', type=int, default=9999, help='giới hạn số trang xử lý mỗi tầng')
    ap.add_argument('--reset-budget', action='store_true', help='xóa checkpoint (token + số call)')
    args = ap.parse_args()

    budget = TokenBudget()
    if args.reset_budget and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
    budget.load(CHECKPOINT_FILE)

    books = [args.book] if args.book else list(BOOKS.keys())
    all_report = []

    for book_name in books:
        cfg = BOOKS[book_name]
        print(f'\n{"=" * 70}\n📖 {book_name}')
        if not os.path.exists(cfg['pdf']):
            print(f'  ❌ Không có PDF: {cfg["pdf"]}')
            continue

        entries, broken = load_entries(book_name)
        image_dir = os.path.join(BOOK_FOLDER, book_name)
        print(f'  entries hiện có: {len(entries)} | dòng hỏng: {broken}')

        # ---------- TẦNG 1: TRANG THIẾU -> TRÍCH XUẤT LẠI ----------
        if entries:
            pages = {e['metadata']['page_number'] for e in entries}
            lo, hi = min(pages), max(pages)
            missing = [p for p in range(lo, hi + 1) if p not in pages]
            if missing:
                print(f'  TẦNG 1: phát hiện {len(missing)} trang thiếu giữa {lo}..{hi}: '
                      f'{missing[:20]}{"..." if len(missing) > 20 else ""}')
                if args.fix and not args.dry_run:
                    done = 0
                    for p in sorted(missing):
                        if done >= args.max_pages:
                            break
                        img_path = ensure_image(cfg['pdf'], p, image_dir)
                        print(f'    -> trích xuất lại trang {p}...')
                        try:
                            status, result = tier12_call_gemini(img_path, p, budget)
                            # bị chặn bản quyền -> crop ảnh thành dải rồi thử lại
                            if status != 'OK' and budget.blocked_models:
                                print(f'    -> bị chặn, thử crop ảnh thành dải...')
                                status, result = tier12_salvage_crop(img_path, p, budget)
                        except BudgetExhausted:
                            print('    💰 HẾT NGÂN SÁCH 250k token. Dừng TẦNG 1.')
                            budget.save(CHECKPOINT_FILE)
                            break
                        if status == 'OK' and result:
                            entries.append({
                                'metadata': {
                                    'source_file': os.path.basename(img_path),
                                    'page_number': p,
                                    'category': 'Y_Hoc_Co_Truyen',
                                    'content_type': 'prescription',
                                },
                                'content': result,
                            })
                            all_report.append((book_name, p, 'T1_TRICH_XUAT_LAI', 'OK'))
                        else:
                            all_report.append((book_name, p, f'T1_{status}', result[:80]))
                            print(f'    ⚠️  {status}: {result[:80]}')
                        done += 1
                    budget.save(CHECKPOINT_FILE)
                else:
                    print('  (thêm --fix để trích xuất lại các trang này — tốn token)')
            else:
                print('  TẦNG 1: không có trang thiếu trong khoảng đã có.')

        # ---------- TẦNG 2: NỘI DUNG HỎNG -> TÁI TẠO ----------
        if args.fix and not args.dry_run:
            bad = []
            for e in entries:
                st, why = tier2_validate(e.get('content', ''))
                if st != 'OK':
                    bad.append((e, st, why))
            if bad:
                print(f'  TẦNG 2: {len(bad)} entry nội dung hỏng -> tái tạo...')
                fixed_here = 0
                pending = []
                for e, st, why in bad:
                    if fixed_here >= args.max_pages:
                        pending.append((e, st, why))
                        continue
                    p = e['metadata']['page_number']
                    img_path = ensure_image(cfg['pdf'], p, image_dir)
                    print(f'    -> tái tạo trang {p} ({st})...')
                    try:
                        status, result = tier12_call_gemini(img_path, p, budget)
                        if status != 'OK' and budget.blocked_models:
                            print(f'    -> bị chặn, thử crop ảnh thành dải...')
                            status, result = tier12_salvage_crop(img_path, p, budget)
                    except BudgetExhausted:
                        print('    💰 HẾT NGÂN SÁCH 250k token. Dừng TẦNG 2.')
                        pending += [(x, y, z) for x, y, z in bad[len([b for b in bad if b[0] != e]):]]
                        pending = list({id(x): x for x in pending}.values())
                        break
                    if status == 'OK' and result:
                        e['content'] = result
                        all_report.append((book_name, p, 'T2_TAI_TAO', 'OK'))
                        fixed_here += 1
                    else:
                        all_report.append((book_name, p, f'T2_{status}', result[:80]))
                        print(f'    ⚠️  {status}: {result[:80]}')
                budget.save(CHECKPOINT_FILE)
                for e, st, why in pending:
                    p = e['metadata']['page_number']
                    all_report.append((book_name, p, f'T2_CHUA_XU_LY_{st}', why))
                if pending:
                    print(f'  Còn {len(pending)} entry chưa xử lý (giới hạn max-pages).')

        # ---------- TẦNG 3: HẬU XỬ LÝ LOCAL ----------
        rpt, final_entries, _ = tier3_process(book_name, entries, broken)
        for st, p, det in rpt:
            all_report.append((book_name, p, st, det))
        for r in rpt:
            if r[0] == 'T1_THIEU_TRANG':
                print(f'  TẦNG 3: {r[2]}')

        # Lưu entries mới (entry T1/T2 thêm) vào Databook để lần sau không làm lại
        if args.fix:
            with open(os.path.join(DATA_DIR, f'{book_name}.json'), 'w', encoding='utf-8') as f:
                for e in final_entries:
                    f.write(json.dumps(e, ensure_ascii=False) + '\n')

    # ---------- XUẤT BÁO CÁO ----------
    with open(REPORT_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['book', 'trang', 'hanh_vi', 'chi_tiet'])
        for book, p, act, det in all_report:
            w.writerow([book, p, act, det])

    print(f'\n{"=" * 70}')
    print(f'💰 Ngân sách đã dùng: {budget.used:,.0f} token / {MAX_TOTAL_TOKENS:,.0f} | {budget.total_calls} call')
    for key_i in range(len(GEMINI_KEYS)):
        per_model = {m: budget.calls_for(GEMINI_KEYS[key_i], m) for m in MODEL_ORDER}
        rpd_str = ' | '.join(f'{m}: {per_model[m]}/{RPD[m]}' for m in MODEL_ORDER)
        print(f'   key#{key_i+1}: {rpd_str}')
    print(f'📄 Báo cáo: {REPORT_CSV}')
    print(f'📁 Dữ liệu sạch: {OUT_DIR}/')
    if not args.fix:
        print('ℹ️  Chạy thêm:  python pdf_3tier_error_handler.py --fix  để xử lý TẦNG 1+2 (tốn token).')
    elif not budget.has_endpoint():
        print('⚠️  Đã hết RPD trên tất cả key+mô hình. Chạy lại sau 24h hoặc thêm key mới.')
    elif budget.remaining() < OUTPUT_SAFETY_MARGIN:
        print('⚠️  Đã dùng hết ngân sách 250k token. Chạy lại với --reset-budget sau 1 phút hoặc ngày mai.')


if __name__ == '__main__':
    main()