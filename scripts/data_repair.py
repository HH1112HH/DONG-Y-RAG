# -*- coding: utf-8 -*-
"""
Sửa lỗi OCR/văn bản trong dữ liệu JSONL (sai dấu, sai chữ).
- Tự sửa (AUTO) chỉ khi bằng chứng mạnh:
    * Từ bị thiếu dấu hoàn toàn (token == dạng không dấu), có DUY NHẤT 1 dạng
      đúng trong từ điển, dạng đó xuất hiện trong dữ liệu với tần suất >= 3x.
    * Từ bị dính 2 từ (vd: chamtruoc) và có đúng 1 cách tách mà cả 2 nửa đều
      nằm trong từ điển.
- Mọi thứ khác -> REVIEW: ghi vào CSV kèm gợi ý, bối cảnh, số trang.
- KHÔNG ghi đè dữ liệu gốc: ghi kết quả sang Databook_fixed/.

Vòng lặp chỉnh sửa:
  1. Chạy script -> xem data_repair_report.csv
  2. Ép sửa 1 từ:   thêm dòng "saiviet|dungsua"   vào data_repair_overrides.txt
     Ép sửa 1 cụm:  thêm dòng "sai cum|dung cum"  vào data_repair_phrases.txt
                    (vd: "ba đớt|bà dột" - áp dụng trước, không phân biệt hoa/thường)
     Bỏ qua 1 từ:   thêm dòng "tu_goc"            vào data_repair_keep.txt
  3. Chạy lại -> khi ưng: copy Databook_fixed/* sang Databook/
"""
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

# ===== CONFIG =====
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = 'Databook'
OUT_DIR = 'Databook_fixed'
WORDLIST = 'words_vn_big.txt'
OVERRIDE_FILE = 'data_repair_overrides.txt'
PHRASE_FILE = 'data_repair_phrases.txt'
KEEP_FILE = 'data_repair_keep.txt'
REPORT_CSV = 'data_repair_report.csv'
SKIP_FREQ_ABOVE = 100      # tần suất cao hơn -> coi là từ chuẩn, bỏ qua
AUTO_MAX_FREQ = 5          # chỉ tự sửa token xuất hiện ít (lỗi lẻ)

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
                    out.add(ln.lower())
    return out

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

def tokenize(text):
    return re.findall(r'[\w\u0300-\u036f]+', text)

# ===== STEP 1 =====
print('Đọc từ điển và dữ liệu...')
words = set()
for wl in (WORDLIST, 'words_vn.txt'):
    if os.path.exists(wl):
        for ln in load_lines(wl):
            words.update(ln.split())
print(f'  wordset: {len(words)} từ')

keep = load_lines(KEEP_FILE)

def load_overrides(path):
    ov = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for ln in f:
                ln = ln.strip()
                if ln and not ln.startswith('#') and '|' in ln:
                    wrong, right = ln.split('|', 1)
                    ov[wrong.lower()] = right.lower()
    return ov

overrides = load_overrides(OVERRIDE_FILE)
print(f'  keep: {len(keep)} | overrides: {len(overrides)}')

entries = load_entries()
for e in entries:
    e['content'] = nfc(e['content'])
print(f'  entries: {len(entries)}')

# ===== STEP 1.5: SỬA CỤM TỪ (ưu tiên cao nhất) =====
def load_phrases(path):
    ph = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for ln in f:
                ln = ln.strip()
                if ln and not ln.startswith('#') and '|' in ln:
                    wrong, canon = ln.split('|', 1)
                    wl = wrong.lower().split()
                    if len(wl) > 1:
                        ph[wrong.lower()] = canon
    return ph

phrases = load_phrases(PHRASE_FILE)
for k in sorted(phrases, key=lambda k: -len(k.split())):
    canon = phrases[k]
    canon_tokens = set(canon.split())
    if canon_tokens <= words:
        words.update(canon_tokens)   # cho phép token chuẩn trong cụm không bị cờ
    rx = re.compile(r'(?<![\w\u0300-\u036f])' +
                    re.escape(k).replace(r'\ ', r'\s+') +
                    r'(?![\w\u0300-\u036f])', re.IGNORECASE)
    for e in entries:
        def repl(m, canon=canon):
            cw = canon.split()
            ow = m.group(0).split()
            out = []
            for i, w in enumerate(cw):
                if i < len(ow) and ow[i].isupper():
                    out.append(w.upper())
                elif w[:1].isupper() or (i < len(ow) and ow[i][:1].isupper()):
                    out.append(w[:1].upper() + w[1:])
                else:
                    out.append(w)
            return ' '.join(out)
        e['content'] = rx.sub(repl, e['content'])
        e['obj']['content'] = e['content']
if phrases:
    print(f'  cụm từ: {len(phrases)} -> đã áp dụng')

# ===== STEP 2: THỐNG KÊ & PHÂN LOẠI =====
tok_cnt = Counter()
tok_pages = {}
tok_ctx = {}
for e in entries:
    page = str(e['obj'].get('metadata', {}).get('page_number', '?'))
    for t in tokenize(e['content']):
        t = t.lower()
        if t.isalpha():
            tok_cnt[t] += 1
            tok_pages.setdefault(t, set()).add(page)
            tok_ctx.setdefault(t, e['content'])

stripped_to_words = defaultdict(set)
for w in words:
    stripped_to_words[strip_acc(w)].add(w)

def corpus_strip_family(t):
    """Các từ xuất hiện trong dữ liệu có cùng dạng không dấu."""

    sf = set()
    for w in tok_cnt:
        if strip_acc(w) == strip_acc(t):
            sf.add(w)
    sf.discard(t)
    return sf

def suggestions_for(t):
    """Gợi ý: (1) cùng dạng không dấu trong từ điển, (2) cùng dạng không dấu
    trong dữ liệu, (3) từ điển gần chữ (edit <= 2 trên dạng NFD)."""

    pool = {}
    for w in stripped_to_words.get(strip_acc(t), set()):
        pool.setdefault(w, 0)
    for w in corpus_strip_family(t):
        pool.setdefault(w, 1)
    base = nfd_seq(t)
    for w in words:
        if w in pool:
            continue
        if abs(len(base) - len(w)) > 2:
            continue
        d = edit_dist(base, nfd_seq(w))
        if d <= 2:
            pool[w] = min(pool.get(w, 9), 2)
    pool.pop(t, None)
    return sorted(pool, key=lambda w: (pool[w], -(w in words), w not in tok_cnt))

fixed_map = {}
report = []

for t, freq in tok_cnt.items():
    if t in overrides:
        fixed_map[t] = overrides[t]
        report.append(('OVERRIDE', t, freq, overrides[t], 'ép buộc'))
        continue
    if t in keep:
        continue
    if len(t) < 3 or freq > SKIP_FREQ_ABOVE:
        continue
    if t in words:
        continue
    if re.fullmatch(r'[a-z]{4,}', t):       # tên khoa học / latin
        continue
    if re.fullmatch(r'[ivxlcdm]+', t):      # số La Mã (chương III, VII...)
        continue
    if re.fullmatch(r'[a-z]{1,3}', t) and freq <= 3:   # junk latin lẻ
        continue

    sug = suggestions_for(t)

    # AUTO 1: thiếu dấu hoàn toàn + duy nhất 1 dạng đúng (+ dạng đó xuất hiện
    # trong dữ liệu với tần suất >= 3x lỗi)
    if t == strip_acc(t) and freq <= AUTO_MAX_FREQ:
        cands = [w for w in stripped_to_words.get(t, set())
                 if w in tok_cnt and tok_cnt[w] >= 3 * freq]
        if len(cands) == 1:
            fixed_map[t] = cands[0]
            report.append(('AUTO', t, freq, cands[0], 'thiếu dấu, 1 ứng viên'))
            continue

    # AUTO 2: từ dính -> tách (chỉ khi đúng 1 cách tách, cả 2 nửa hợp lệ)
    if not sug and len(t) <= 16 and t == strip_acc(t):
        splits = [t[:i] + ' ' + t[i:] for i in range(3, len(t) - 2)
                  if t[:i] in words and t[i:] in words]
        if len(splits) == 1:
            fixed_map[t] = splits[0]
            report.append(('AUTO', t, freq, splits[0], 'tách từ dính'))
            continue

    if not sug:
        continue
    label = 'CAO (hệ thống)' if freq >= 10 else 'thấp'
    report.append(('REVIEW', t, freq, ' | '.join(
        f'{w}({tok_cnt.get(w,0)})' for w in sug[:8]), label))

# ===== STEP 3: ÁP DỤNG =====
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

# ===== STEP 4: XUẤT =====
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
    import csv
    w = csv.writer(f)
    w.writerow(['hanh_vi', 'tu_goc', 'tan_so', 'goi_y_dung', 'uu_tien',
                'trang', 'boi_canh'])
    for act, t, freq, sug, note in sorted(
            report, key=lambda r: (r[0] != 'AUTO', r[0], -r[2])):
        snip = re.sub(r'\s+', ' ', tok_ctx.get(t, ''))[:110]
        w.writerow([act, t, freq, sug, note,
                    ','.join(sorted(tok_pages[t])[:5]), snip])

# ===== STEP 5: TÓM TẮT =====
autos = [r for r in report if r[0] == 'AUTO']
revs = [r for r in report if r[0] == 'REVIEW']
print('\n===== KẾT QUẢ =====')
print(f'Tổng entry: {written}')
print(f'AUTO sửa: {len(autos)} | REVIEW: {len(revs)} | Thay thế: {changed} chỗ')
print(f'Đã ghi: {OUT_DIR}/ (+ {REPORT_CSV})')
print('\nAUTO (kiểm tra trong CSV):')
for r in autos:
    print(f'  {r[1]} -> {r[3]}   ({r[4]})')
print('\nREVIEW ưu tiên CAO (hệ thống) - mẫu:')
for r in [x for x in revs if 'CAO' in x[4]][:20]:
    print(f'  {r[1]} x{r[2]} -> {r[3]}')
print('\nDữ liệu gốc Databook/ không đổi. Duyệt CSV rồi chạy lại với overrides/keep nếu cần.')