# -*- coding: utf-8 -*-
"""
rebuild_chunks.py — Semantic chunking tối ưu cho RAG local (bge-m3 + Ollama granite)

Dữ liệu: 1043 trang, mỗi trang = 1 vị thuốc/bài thuốc (median 1276 ký tự), hầu hết có heading ###.

Vấn đề chunk cũ (300 ký tự / overlap 50 trong Final.ipynb):
  - Cắt xé giữa bài thuốc, mất tiêu đề ### -> embedding không có ngữ cảnh.
  - Chunk 300 ký tự quá nhỏ: 1 bài thuốc bị vỡ thành 5-6 mảnh -> LLM local phải ghép lại.
  - FAISS index (7012 vector) không khớp chunks.pkl -> retrieval trả về chunk lệch vị trí (rác).

Chiến lược mới (semantic + model-aware):
  1. Lọc trang rác (Gemini trả 'Here is the original image'/'Chỉ trả về nội dung Markdown').
  2. Tách theo cây heading `#{1,4}`: mỗi section = 1 chunk tự nhiên (1 vị thuốc / 1 mục).
  3. Tiêm heading cha vào mỗi chunk (kể cả chunk con khi section bị chia nhỏ):
        ## Chương...
        ### Tên bài thuốc
        Nội dung...
     -> embedding hiểu đúng ngữ cảnh, retrieval chuẩn hơn hẳn.
  4. Section quá dài: chia theo bullet (kể cả dạng '> - '), rồi theo câu (luôn cắt đúng
     ranh giới câu), cuối cùng mới cắt cứng. Dùng vòng lặp, KHÔNG đệ quy depth -> không
     còn chunk khổng lồ 164k ký tự.
  5. MAX_CHARS=1500 (~400 token tiếng Việt): khớp bge-m3 max_seq_length=512 và 4-5 chunk
     vừa context Ollama granite4.1:3b (num_ctx=8192). Median trang 1276 ký tự -> hầu hết
     1 trang = 1 chunk: không cần overlap (chunk tự nhiên đã liền mạch).
  6. Dedup dòng lặp liên tiếp (dữ liệu OCR/Gemini bị lặp hàng nghìn dòng), bỏ số trang.

Chạy : python rebuild_chunks.py
Xuất : Saved_Model/chunks.pkl (list[str]) + Saved_Model/chunks_meta.pkl (list[dict])
Sau  : python rebuild_index_bgem3.py  (encode bge-m3 + dựng lại FAISS)
"""
import json
import os
import pickle
import re
import sys
import unicodedata

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA_DIR = 'Databook_fixed'
OUT_CHUNKS = os.path.join('Saved_Model', 'chunks.pkl')
OUT_META = os.path.join('Saved_Model', 'chunks_meta.pkl')

# bge-m3 max_seq_length=512 token, tiếng Việt ~3.5-4 ký tự/token -> ~1500-1800 ký tự an toàn
MAX_CHARS = 1500
MIN_CHARS = 40

# Rác do Gemini OCR trả về (lỗi không đọc được ảnh)
JUNK_MARKERS = (
    'here is the original image',
    'chỉ trả về nội dung markdown',
    'chỉ trả về nội dung',
    'không thể trả lời câu hỏi này',
    'unable to answer',
)


def nfc(t):
    return unicodedata.normalize('NFC', t)


def is_junk(text):
    t = text.lower()
    return any(m in t for m in JUNK_MARKERS)


def dedup_consecutive(text):
    """Dòng lặp liên tiếp giữ tối đa 3 lần (OCR/Gemini hay sinh hàng nghìn dòng trùng)."""
    out, cnt, prev = [], 0, None
    for ln in text.splitlines():
        key = ln.strip()
        if key and key == prev:
            cnt += 1
            if cnt > 2:
                continue
        else:
            cnt = 0
            prev = key
        out.append(ln)
    return '\n'.join(out)


def strip_page_numbers(text):
    """Bỏ dòng chỉ có số (số trang in dưới đáy)."""
    return '\n'.join(ln for ln in text.splitlines() if not re.fullmatch(r'\s*\d{1,4}\s*', ln))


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
                meta = obj.get('metadata', {})
                entries.append({
                    'book': fn[:-5],
                    'page': meta.get('page_number'),
                    'source_file': meta.get('source_file', ''),
                    'content': nfc(obj.get('content', '')),
                })
    return entries


BOLD_TITLE_RE = re.compile(r'^\*\*([^*:]{3,60})\*\*$')


def is_bold_title(line):
    """`**Tiêu đề**` (KHÔNG có dấu :) = heading, khác label `**THÀNH PHẦN:**`."""
    m = BOLD_TITLE_RE.match(line.strip())
    if not m:
        return False
    t = m.group(1)
    if re.fullmatch(r'Trang\s+\d+', t):  # số trang in đậm
        return False
    return any(ch.isalpha() for ch in t)


def split_by_headings(content):
    """Tách theo cây heading `#{1,4}` + BOLD-title (`**Tiêu đề**`). Trả list[(heading_chain, body_lines)]."""
    lines = content.splitlines()
    sections, chain, cur_body = [], [], []
    for ln in lines:
        m = re.match(r'^(#{1,4})\s+(.*)', ln)
        if m:
            if cur_body or chain:
                sections.append((list(chain), cur_body))
            level = len(m.group(1))
            chain = [h for h in chain if h[0] < level] + [(level, m.group(2).strip())]
            cur_body = []
        elif is_bold_title(ln):
            if cur_body or chain:
                sections.append((list(chain), cur_body))
            chain = [h for h in chain if h[0] < 4] + [(4, ln.strip().strip('*'))]
            cur_body = []
        else:
            cur_body.append(ln)
    if cur_body or chain:
        sections.append((list(chain), cur_body))
    return sections


def heading_prefix(chain):
    return '\n'.join('#' * lv + ' ' + t for lv, t in chain)


def _hard_cut(text, max_chars):
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def _split_by_sentences(text, max_chars):
    """Chia theo câu, luôn kết thúc ở ranh giới câu. Câu quá dài (bảng không dấu câu) bị cắt cứng."""
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if len(sents) <= 1:
        return _hard_cut(text, max_chars)
    flat = []
    for s in sents:
        if len(s) <= max_chars:
            flat.append(s)
        else:
            flat.extend(_hard_cut(s, max_chars))
    out, cur = [], flat[0]
    for s in flat[1:]:
        if len(cur) + 1 + len(s) <= max_chars:
            cur += ' ' + s
        else:
            out.append(cur)
            cur = s
    out.append(cur)
    return out


def _split_table(text, max_chars):
    """Bảng markdown: chia theo dòng (row) nguyên vẹn. Không đạt -> None để xử lý khác."""
    lines = text.splitlines()
    if sum(1 for ln in lines if ln.lstrip().startswith('|')) < 3:
        return None
    out, cur = [], ''
    for ln in lines:
        if len(cur) + len(ln) + 1 > max_chars and cur:
            out.append(cur.strip())
            cur = ln
        else:
            cur += ('\n' if cur else '') + ln
    if cur.strip():
        out.append(cur.strip())
    if any(len(c) > max_chars for c in out):
        return None
    return out


def split_body(body, max_chars):
    """Chia body dài: bảng -> bullet (kể cả '> - ') -> câu -> cắt cứng.
    Bullet nhỏ liền nhau được gom lại (<= max_chars) để chunk giàu ngữ cảnh hơn."""
    parts = re.split(r'(?m)^(?=(?:>\s*)?(?:[-*+]|\d+[.)])\s+)', body)
    out, cur = [], ''
    for p in parts:
        if not p.strip():
            continue
        if len(p) > max_chars:
            if cur.strip():
                out.append(cur.strip())
                cur = ''
            table = _split_table(p, max_chars)
            if table:
                out.extend(table)
            else:
                out.extend(_split_by_sentences(p, max_chars))
        elif len(cur) + len(p) > max_chars and cur:
            out.append(cur.strip())
            cur = p
        else:
            cur += ('\n' if cur else '') + p
    if cur.strip():
        out.append(cur.strip())
    return out


def section_to_chunks(chain, body_lines, max_chars=MAX_CHARS):
    """Mỗi section -> 1 chunk có heading cha; section quá dài -> chunk con vẫn giữ heading."""
    body = '\n'.join(ln for ln in body_lines if ln.strip()).strip()
    if not body:
        return []
    prefix = heading_prefix(chain)
    text = (prefix + '\n\n' + body) if prefix else body
    if len(text) <= max_chars:
        return [text]
    return [((prefix + '\n\n' + p) if prefix else p) for p in split_body(body, max_chars)]


def chunk_entry(entry):
    content = dedup_consecutive(strip_page_numbers(entry['content']))
    chunks, metas = [], []
    for chain, body_lines in split_by_headings(content):
        for c in section_to_chunks(chain, body_lines):
            c = re.sub(r'\n{3,}', '\n\n', c).strip()
            if len(c) < MIN_CHARS:
                continue
            chunks.append(c)
            metas.append({
                'book': entry['book'],
                'page': entry['page'],
                'source_file': entry['source_file'],
            })
    return chunks, metas


def main():
    entries = load_entries()
    print(f'Entries: {len(entries)}')
    all_chunks, all_meta = [], []
    n_junk = n_trunc = 0
    for e in entries:
        if is_junk(e['content']):
            n_junk += 1
            continue
        cs, ms = chunk_entry(e)
        all_chunks.extend(cs)
        all_meta.extend(ms)
        for c in cs:
            if len(c) > MAX_CHARS + 50:
                n_trunc += 1

    lens = [len(c) for c in all_chunks]
    print(f'Trang rác bỏ qua : {n_junk}')
    print(f'Chunks mới       : {len(all_chunks)}  (cũ: 7012 | bản heading cũ: 3292)')
    print(f'Chunk > ngưỡng   : {n_trunc}')
    print(f'Độ dài           : min={min(lens)} | avg={sum(lens)//len(lens)} | p90={sorted(lens)[int(len(lens)*0.9)]} | max={max(lens)}')
    print(f'Có heading cha   : {sum(1 for c in all_chunks if c.lstrip().startswith("#"))}')
    assert len(all_chunks) == len(all_meta), 'chunks và metadata lệch số lượng!'

    os.makedirs('Saved_Model', exist_ok=True)
    with open(OUT_CHUNKS, 'wb') as f:
        pickle.dump(all_chunks, f)
    with open(OUT_META, 'wb') as f:
        pickle.dump(all_meta, f)
    print(f'Đã lưu: {OUT_CHUNKS} + {OUT_META}')


if __name__ == '__main__':
    main()
