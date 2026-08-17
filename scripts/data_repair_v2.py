# -*- coding: utf-8 -*-
"""
data_repair_v2.py — Sửa lỗi OCR/chính tả 3 tầng cho Databook/ (không đụng dữ liệu gốc)

TẦNG 1 (Dictionary + thống kê nội bộ): AUTO sửa khi bằng chứng rất mạnh
  - R1: token thiếu dấu hoàn toàn, DUY NHẤT 1 dạng đúng trong từ điển,
        dạng đó xuất hiện trong dữ liệu >= 3x tần suất lỗi.
  - R2: token dính 2 từ, đúng 1 cách tách, cả 2 nửa có trong từ điển.
  - R3 (mới): token sai dấu nhẹ (edit-distance 1 trên NFD), duy nhất 1 ứng viên
        đúng trong từ điển VÀ ứng viên xuất hiện trong dữ liệu >= 3x tần suất lỗi.
TẦNG 3 (Từ điển chuyên ngành — BẢO VỆ): danh sách thuốc dễ nhầm (nhập từ user)
  - Token thuộc cụm thuật ngữ được bảo vệ -> KHÔNG AUTO, đẩy xuống REVIEW
    (vd: Hoài sơn/Hoại sơn, Kỷ tử/Ký tử, Địa hoàng/Đại hoàng, ...)
TẦNG 2 (LLM local granite4.1:3b — GỢI Ý, không tự áp):
  - Từ còn REVIEW (tần suất cao, có ngữ cảnh) -> gọi LLM sửa theo ngữ cảnh.
  - Kết quả ghi cột "goi_y_llm" trong CSV, user duyệt trước khi áp.

Mọi thay đổi AUTO chỉ ghi sang Databook_fixed/ (giữ nguyên Databook/).
"""
import json
import os
import re
import sys
import csv
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ===== CONFIG =====
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = 'Databook'
OUT_DIR = 'Databook_fixed'
WORDLIST = 'words_vn_big.txt'
OVERRIDE_FILE = 'data_repair_overrides.txt'
PHRASE_FILE = 'data_repair_phrases.txt'
KEEP_FILE = 'data_repair_keep.txt'
REPORT_CSV = 'data_repair_report_v2.csv'
SKIP_FREQ_ABOVE = 100
AUTO_MAX_FREQ = 8
OLLAMA_URL = 'http://127.0.0.1:11434/api/chat'
LLM_MODEL = 'granite4.1:3b'
LLM_MAX_TOKENS = 30        # số từ REVIEW đưa LLM duyệt (sample)

# ===== TẦNG 3: THUẬT NGỮ CHUYÊN NGÀNH ĐƯỢC BẢO VỆ (user cung cấp) =====
DOMAIN_TERMS = [
    'hoài sơn', 'hoại sơn',
    'kỷ tử', 'ký tử',
    'địa hoàng', 'đại hoàng',
    'tế tân', 'tử tân',
    'mộc thông', 'mộc hương',
    'nhân sâm', 'nhân trần',
    'thăng ma', 'thiên ma', 'ma hoàng',
    'phòng kỷ', 'phòng phong',
    'ngưu bàng tử', 'xa tiền tử',
    'xuyên bối mẫu', 'triết bối mẫu',
    'nam sa sâm', 'bắc sa sâm',
    'xuyên mộc thông', 'quản mộc thông',
    'tang bạch bì', 'tang diệp', 'tang ký sinh',
]

# ===== HELPERS =====
def nfc(t):
    return unicodedata.normalize('NFC', t)

def strip_acc(t):
    return ''.join(c for c in unicodedata.normalize('NFD', t)
                   if not unicodedata.combining(c))

def nfd_seq(t):
    return unicodedata.normalize('NFD', t)

def edit_dist(a, b):
    if abs(len(a) - len(b)) > 2:
        return 9
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def load_lines(path):
    out = set()
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for ln in f:
                ln = ln.strip()
                if ln and not ln.startswith('#'):
                    out.update(ln.split())
    return out

def tokenize(text):
    return re.findall(r'[\w\u0300-\u036f]+', text)

def load_entries():
    entries = []
    for fn in sorted(os.listdir(DATA_DIR)):
        if not fn.endswith(('.json', '.jsonl')):
            continue
        with open(os.path.join(DATA_DIR, fn), encoding='utf-8') as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                entries.append({'file': fn, 'obj': obj,
                                'content': obj.get('content', '')})
    return entries

# ===== TẦNG 3: KIỂM TRA THUẬT NGỮ BẢO VỆ =====
def is_protected(token_lower, ctx_text):
    """Token có nằm trong cụm thuật ngữ được bảo vệ (trong ngữ cảnh) không."""
    for term in DOMAIN_TERMS:
        if term in ctx_text.lower():
            terms_tokens = set(term.split())
            if token_lower in terms_tokens:
                return term
    return None

# ===== TẦNG 2: LLM =====
GEMINI_KEY = os.environ.get('GEMINI_API_KEY', 'PASTE_YOUR_GEMINI_KEY')
GEMINI_MODEL = 'gemini-3.5-flash-lite'

def gemini_chat(prompt, timeout=60):
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_KEY)
    m = genai.GenerativeModel(GEMINI_MODEL)
    resp = m.generate_content(prompt)
    return resp.text

LLM_PROMPT = """Bạn là chuyên gia kiểm tra chính tả văn bản Đông y Việt Nam (YHCT).
Cho từ "{token}" xuất hiện trong các ngữ cảnh sau:
{contexts}
Hỏi: từ "{token}" có phải LỖI CHÍNH TẢ/OCR không? Nếu là tên vị thuốc, bệnh danh hoặc
thuật ngữ chuyên ngành hợp lệ thì KHÔNG phải lỗi.
Trả về JSON duy nhất dạng: {{"is_error": true/false, "fix": "từ sửa đúng hoặc rỗng",
"confidence": "high/medium/low", "reason": "giải thích ngắn"}}"""

def llm_suggest(token, contexts):
    ctx_txt = '\n'.join(f'- {c}' for c in contexts[:3])
    try:
        raw = gemini_chat(LLM_PROMPT.format(token=token, contexts=ctx_txt))
        m = re.search(r'\{.*\}', raw, re.S)
        if not m:
            return {'is_error': False, 'fix': '', 'confidence': 'low',
                    'reason': f'JSON lỗi: {raw[:60]}'}
        out = json.loads(m.group(0))
        return out
    except Exception as e:
        return {'is_error': False, 'fix': '', 'confidence': 'low',
                'reason': f'LLM lỗi: {e}'}

# ===== MAIN =====
print('Đọc từ điển và dữ liệu...')
words = set()
for wl in (WORDLIST, 'words_vn.txt'):
    if os.path.exists(wl):
        words.update(load_lines(wl))
print(f'  wordset: {len(words)} từ')

keep = load_lines(KEEP_FILE)

def load_pairs(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for ln in f:
                ln = ln.strip()
                if ln and not ln.startswith('#') and '|' in ln:
                    w, r = ln.split('|', 1)
                    out[w.lower()] = r
    return out

overrides = load_pairs(OVERRIDE_FILE)
phrases = load_pairs(PHRASE_FILE)
print(f'  keep: {len(keep)} | overrides: {len(overrides)} | phrases: {len(phrases)}')

entries = load_entries()
for e in entries:
    e['content'] = nfc(e['content'])
print(f'  entries: {len(entries)}')

# Cụm từ ép sửa
for k, canon in phrases.items():
    rx = re.compile(r'(?<![\w\u0300-\u036f])' + re.escape(k).replace(r'\ ', r'\s+') +
                    r'(?![\w\u0300-\u036f])', re.IGNORECASE)
    for e in entries:
        e['content'] = rx.sub(canon, e['content'])
        e['obj']['content'] = e['content']
if phrases:
    print(f'  cụm từ ép sửa: {len(phrases)} -> đã áp dụng')

# ===== THỐNG KÊ =====
tok_cnt = Counter()
tok_pages = {}
tok_ctx = {}
for e in entries:
    page = str(e['obj'].get('metadata', {}).get('page_number', '?'))
    for t in tokenize(e['content']):
        t = t.lower()
        if t.isalpha() and len(t) >= 2:
            tok_cnt[t] += 1
            tok_pages.setdefault(t, set()).add(page)
            tok_ctx.setdefault(t, e['content'])

stripped_to_words = defaultdict(set)
for w in words:
    stripped_to_words[strip_acc(w)].add(w)

def corpus_family(t):
    return {w for w in tok_cnt if strip_acc(w) == strip_acc(t) and w != t}

def dict_nfd_neighbors(t, max_dist=2):
    base = nfd_seq(t)
    out = {}
    for w in words:
        if abs(len(base) - len(nfd_seq(w))) > max_dist + 1:
            continue
        d = edit_dist(base, nfd_seq(w))
        if d <= max_dist:
            out[w] = d
    return out

# ===== PHÂN LOẠI & SỬA =====
fixed_map = {}
report = []
llm_queue = []

for t, freq in tok_cnt.items():
    if t in overrides:
        fixed_map[t] = overrides[t]
        report.append(('OVERRIDE', t, freq, overrides[t], 'ép buộc', ''))
        continue
    if t in keep or t in words or freq > SKIP_FREQ_ABOVE:
        continue
    if len(t) < 3:
        continue
    if re.fullmatch(r'[a-z]{4,}', t) or re.fullmatch(r'[ivxlcdm]+', t):
        continue

    prot = None
    if t in {tt for term in DOMAIN_TERMS for tt in term.split()}:
        prot = t
    ctxs = [e['content'] for e in entries if t in e['content'].lower()]
    if prot is None:
        for c in ctxs[:5]:
            prot = is_protected(t, c)
            if prot:
                break

    # R1: thiếu dấu hoàn toàn
    if t == strip_acc(t) and freq <= AUTO_MAX_FREQ:
        cands = [w for w in stripped_to_words.get(t, set())
                 if w in tok_cnt and tok_cnt[w] >= 3 * freq]
        if len(cands) == 1 and prot is None:
            fixed_map[t] = cands[0]
            report.append(('AUTO-R1', t, freq, cands[0], 'thiếu dấu, 1 ứng viên', ''))
            continue

    # R2: từ dính
    if len(t) <= 16 and t == strip_acc(t):
        splits = [t[:i] + ' ' + t[i:] for i in range(3, len(t) - 2)
                  if t[:i] in words and t[i:] in words]
        if len(splits) == 1 and prot is None:
            fixed_map[t] = splits[0]
            report.append(('AUTO-R2', t, freq, splits[0], 'tách từ dính', ''))
            continue

    # R3: sai dấu nhẹ (edit 2 trên NFD) — chỉ AUTO khi DUY NHẤT 1 ứng viên mạnh
    # và độ dài NFD gần (chênh <= 1 ký tự) — tránh sửa nhầm từ mượn (ápxe, sirô...)
    if prot is None and freq <= AUTO_MAX_FREQ:
        nbrs = dict_nfd_neighbors(t)
        cands = [w for w, d in nbrs.items()
                 if w in tok_cnt and tok_cnt[w] >= 3 * freq
                 and abs(len(nfd_seq(w)) - len(nfd_seq(t))) <= 1]
        if len(cands) == 1 and cands[0] != t:
            fixed_map[t] = cands[0]
            report.append(('AUTO-R3', t, freq, cands[0], 'sai dấu nhẹ, 1 ứng viên mạnh', ''))
            continue

    # REVIEW (hoặc PROTECTED)
    sug = ''
    fam = corpus_family(t)
    for w in sorted(fam, key=lambda w: -tok_cnt[w])[:5]:
        sug += f'{w}({tok_cnt[w]}) '
    if not sug:
        nbrs = dict_nfd_neighbors(t, 2)
        sug = ' '.join(f'{w}' for w in sorted(nbrs, key=lambda w: nbrs[w])[:5])
    note = 'THUẬT NGỮ BẢO VỆ' if prot else ('CAO' if freq >= 10 else 'thấp')
    if prot:
        note += f' [{prot}]'
    if freq >= 3 and freq <= 100:
        llm_queue.append(t)
    report.append(('REVIEW', t, freq, sug.strip(), note, ''))

# ===== TẦNG 2: LLM cho từ REVIEW có tần suất đáng kể =====
if llm_queue:
    print(f'\nTẦNG 2: LLM duyệt {len(llm_queue)} từ (sample {LLM_MAX_TOKENS})...')
    llm_queue.sort(key=lambda t: -tok_cnt[t])
    llm_done = []
    for t in llm_queue[:LLM_MAX_TOKENS]:
        ctxs = [e['content'] for e in entries if t in e['content'].lower()]
        ctxs = [re.sub(r'\s+', ' ', c) for c in ctxs]
        ctxs = [c for c in ctxs if len(c) < 400][:4]
        r = llm_suggest(t, ctxs)
        note = f"LLM: {r.get('confidence', '')} - {r.get('reason', '')[:80]}"
        if r.get('is_error') and r.get('fix'):
            report.append(('LLM-GỢI Ý', t, tok_cnt[t], r['fix'], note, ''))
        else:
            report.append(('REVIEW-LLM', t, tok_cnt[t], '', note, ''))
        llm_done.append(t)
        time.sleep(0.3)

# ===== ÁP DỤNG (chỉ AUTO/OVERRIDE vào bản copy) =====
def case_apply(orig, repl):
    if orig[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl

changed = 0
for e in entries:
    def repl(m):
        global changed
        w = m.group(0)
        f = fixed_map.get(w.lower())
        if f is not None:
            changed += 1
            return case_apply(w, f)
        return w
    e['content'] = re.sub(r'[\w\u0300-\u036f]+', repl, e['content'])
    e['obj']['content'] = e['content']

# ===== XUẤT =====
os.makedirs(OUT_DIR, exist_ok=True)
written = 0
for fn in sorted({e['file'] for e in entries}):
    with open(os.path.join(OUT_DIR, fn), 'w', encoding='utf-8') as f:
        for e in entries:
            if e['file'] == fn:
                json.dump(e['obj'], f, ensure_ascii=False)
                f.write('\n')
                written += 1

with open(REPORT_CSV, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(['hanh_vi', 'tu_goc', 'tan_so', 'goi_y_dung', 'uu_tien',
                'trang', 'boi_canh'])
    for act, t, freq, sug, note, _ in sorted(
            report, key=lambda r: (r[0] != 'AUTO-R1' and r[0] != 'AUTO-R2' and r[0] != 'AUTO-R3' and r[0] != 'OVERRIDE', r[0], -r[2])):
        snip = re.sub(r'\s+', ' ', tok_ctx.get(t, ''))[:110]
        w.writerow([act, t, freq, sug, note,
                    ','.join(sorted(tok_pages[t])[:5]), snip])

print('\n===== KẾT QUẢ =====')
print(f'Tổng entry: {written}')
autos = [r for r in report if r[0].startswith('AUTO')]
revs = [r for r in report if r[0] == 'REVIEW']
prot = [r for r in report if 'BẢO VỆ' in r[4]]
llms = [r for r in report if r[0].startswith('LLM') or r[0] == 'REVIEW-LLM']
print(f'AUTO: {len(autos)} | REVIEW: {len(revs)} | BẢO VỆ: {len(prot)} | LLM: {len(llms)} | Thay thế: {changed} chỗ')
print(f'Đã ghi: {OUT_DIR}/ + {REPORT_CSV}')
print('\nAUTO:')
for r in autos:
    print(f'  {r[1]} -> {r[3]}   ({r[4]})')
print('\nBẢO VỆ (thuật ngữ chuyên ngành — cần duyệt tay):')
for r in prot[:20]:
    print(f'  {r[1]} x{r[2]} -> {r[3]}   {r[4]}')
print('\nLLM gợi ý (mẫu):')
for r in llms[:10]:
    print(f'  {r[1]} x{r[2]} -> {r[3]}   {r[4]}')
print('\nDữ liệu gốc Databook/ KHÔNG đổi. Duyệt CSV rồi chạy lại với overrides/keep nếu cần.')