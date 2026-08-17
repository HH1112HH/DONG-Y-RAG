# -*- coding: utf-8 -*-
"""
Fine-tune embedding model bằng cặp (query, chunk) sinh tự động từ LLM.
Pipeline:
  1. Đọc chunks (Saved_Model/chunks.pkl), lọc chunk có nội dung thật (không phải
     trang chỉ mục/trống), lấy mẫu cân bằng theo 3 file nguồn.
  2. Gọi LLM local (Ollama granite4.1:3b) để sinh 2-3 câu hỏi tự nhiên cho
     từng chunk (batch 5 chunk/call, JSON). Kết quả lưu data/queries_generated.json.
  3. Train MultipleNegativesRankingLoss trên model base (mặc định keepitreal/
     vietnamese-sbert, có thể đổi --base bkai-foundation-models/vietnamese-bi-encoder)
     - Negative tự nhiên: các chunk khác trong batch (in-batch hard negatives).
  4. Eval trước/sau trên bộ test chuẩn (25 câu in-scope): Precision@1/5, MRR.
Chạy:
  python finetune_embedding.py            # sinh data + train + eval
  python finetune_embedding.py --gen-only
  python finetune_embedding.py --train-only
  python finetune_embedding.py --base bkai-foundation-models/vietnamese-bi-encoder
  python finetune_embedding.py --epochs 3 --batch-size 24 --max-chunks 400
Yêu cầu: Ollama đang chạy và đã pull granite4.1:3b (ollama pull granite4.1:3b).
"""
import argparse, json, os, pickle, random, re, time, urllib.request
import numpy as np

OLLAMA_HOST = 'http://localhost:11434'
OLLAMA_MODEL = 'granite4.1:3b'
DATA_FOLDER = 'Databook'
SAVE_FOLDER = 'Saved_Model'
GEN_FILE = 'data/queries_generated.json'
OUT_MODEL = os.path.join(SAVE_FOLDER, 'finetuned_vietnamese-sbert')
BASE_MODEL = 'keepitreal/vietnamese-sbert'

PROMPT = """Bạn là chuyên gia YHCT. Với từng đoạn tài liệu dưới đây, hãy đặt {n} câu hỏi
mà người dùng tra cứu thực sự muốn hỏi, để câu trả lời nằm trong đoạn đó.
Yêu cầu:
- Câu hỏi tự nhiên, ngắn gọn như người bệnh/người nhà hỏi (không chép nguyên văn).
- Dùng đúng tên cây thuốc/bài thuốc/vị thuốc xuất hiện trong đoạn (chuẩn hóa tên: Bả dột, Trạch lan, Cà dột là cùng một cây - luôn viết "Bả dột").
- Trả về CHỈ JSON mảng, mỗi phần tử là một câu hỏi.

Các đoạn:
[{idx}] {chunk}

JSON:"""

test_queries = [
    {"query": "Trị đau răng bằng Đông y như thế nào?", "keywords": ["ngậm", "súc", "rượu", "đau răng", "đau họng"]},
    {"query": "Các phương pháp dùng thuốc ngoài da trong YHCT?", "keywords": ["tắm ngâm", "bôi", "đắp", "chườm", "cao dán", "xoa bóp"]},
    {"query": "Cách thu hái và bảo quản thuốc YHCT?", "keywords": ["thu hái", "bảo quản", "thời gian", "hoạt chất"]},
    {"query": "Thuốc YHCT gồm những thành phần nào?", "keywords": ["thực vật", "động vật", "khoáng vật", "chế phẩm hoá học"]},
    {"query": "Triệu chứng và cách chữa suy nhược cơ thể?", "keywords": ["suy nhược cơ thể", "hư lao", "bẩm sinh", "tỳ vị"]},
    {"query": "Bài thuốc Bổ khí thang trị bệnh gì?", "keywords": ["Bổ khí thang", "ho", "thở ngắn", "bổ phế khí"]},
    {"query": "Tỳ khí hư có triệu chứng và cách chữa thế nào?", "keywords": ["tỳ khí hư", "kiên tỳ ích khí", "ăn kém", "ỉa lỏng"]},
    {"query": "Châm cứu chữa ho do phế khí hư như thế nào?", "keywords": ["châm cứu", "Phế du", "Cao hoang", "Túc tam lý", "Chiến trung"]},
    {"query": "Bài thuốc Bảo nguyên thang gồm những vị gì?", "keywords": ["Bảo nguyên thang", "Đảng sâm", "Hoàng kỳ"]},
    {"query": "Chữa ỉa chảy mạn tính bằng Đông y?", "keywords": ["ỉa chảy mạn", "viêm đại tràng mạn", "tỳ khí hư"]},
    {"query": "Cây Bà dột có tác dụng gì?", "keywords": ["Bà dột", "Bả dột", "Ba đớt", "Ba dót", "Eupatorium"]},
    {"query": "Cây thuốc nào chữa lở ghẻ?", "keywords": ["tắm ngâm", "lở ghẻ", "bệnh ngoài da"]},
    {"query": "Cách dùng cây thuốc chữa đau nhức gân xương?", "keywords": ["xoa bóp", "rượu thuốc", "đau nhức", "sưng"]},
    {"query": "Xoa phấn trị ra mồ hôi tay chân gồm những vị gì?", "keywords": ["xoa phấn", "ra mồ hôi tay chân", "Long cốt", "Mẫu lệ"]},
    {"query": "Bệnh ngoài da có những phương pháp điều trị nào?", "keywords": ["bệnh ngoài da", "bôi", "đắp", "cao dán", "thổi mũi"]},
    {"query": "Dán cao chữa mụn nhọt thế nào?", "keywords": ["cao dán", "dầu vừng", "sáp ong", "mụn nhọt"]},
    {"query": "Chữa ho có đờm bằng Đông y?", "keywords": ["ho", "đờm", "phế"]},
    {"query": "Các thể bệnh đau dạ dày theo YHCT?", "keywords": ["đau dạ dày", "tỳ vị", "đau bụng"]},
    {"query": "Vị thuốc Hoàng kỳ có tác dụng gì?", "keywords": ["Hoàng kỳ"]},
    {"query": "Các bài thuốc trị chứng hư lao?", "keywords": ["hư lao", "suy nhược cơ thể", "bổ dưỡng"]},
    {"query": "Phương pháp xoa bóp trong YHCT?", "keywords": ["xoa bóp", "rượu thuốc", "viêm khớp"]},
    {"query": "Các cây thuốc thông dụng ở đồng bằng Việt Nam?", "keywords": ["cây thuốc thông dụng", "đồng bằng"]},
    {"query": "Thuốc đông y có tác dụng phụ không?", "keywords": ["kiêng kỵ", "chú ý", "lưu ý"]},
    {"query": "Cách sấy khô và chế biến thuốc YHCT?", "keywords": ["chế biến", "sấy khô", "bảo quản"]},
    {"query": "Trị đau khớp bằng Đông y?", "keywords": ["đau khớp", "viêm khớp", "xoa bóp"]},
]

def clean_chunk(c):
    """Lọc chunk không phải nội dung (trang chỉ mục, dư metadata, quá ngắn)."""
    c = re.sub(r'metadata:\s*\{.*?\}\.?\s*content:\s*', '', c, flags=re.S)
    c = re.sub(r'\s+', ' ', c).strip()
    if len(c) < 60:
        return None
    low = c.lower()
    for bad in ['bảng tra cứu theo vần', 'các con số chỉ số trang']:
        if bad in low:
            return None
    return c

def ollama_chat(prompt, model=OLLAMA_MODEL, host=OLLAMA_HOST, timeout=600, num_ctx=8192):
    """Gọi model local qua API /api/chat, ép JSON bằng format='json'.
    num_ctx cố định 8192: model gốc có context 262144, nếu để mặc định
    Ollama cấp KV cache lớn vượt VRAM 6GB -> rơi xuống CPU, chậm nghiêm trọng."""
    body = json.dumps({
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'format': 'json',
        'stream': False,
        'keep_alive': -1,
        'options': {'temperature': 0.7, 'num_ctx': num_ctx},
    }).encode('utf-8')
    req = urllib.request.Request(
        f'{host}/api/chat', data=body,
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return data['message']['content']

def gen_queries(args):
    os.makedirs('data', exist_ok=True)
    if os.path.exists(GEN_FILE):
        with open(GEN_FILE, encoding='utf-8') as f:
            return json.load(f)

    with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
        chunks = pickle.load(f)
    cleaned = [(i, clean_chunk(c)) for i, c in enumerate(chunks)]
    cleaned = [(i, c) for i, c in cleaned if c]
    random.seed(42)
    random.shuffle(cleaned)
    sampled = cleaned[:args.max_chunks]
    print(f'Chunks sạch: {len(cleaned)} | lấy mẫu: {len(sampled)}')

    out = []
    done_ids = set()
    if os.path.exists(GEN_FILE + '.partial'):
        with open(GEN_FILE + '.partial', encoding='utf-8') as f:
            prev = json.load(f)
        out = list(prev)
        done_ids = {p['chunk_id'] for p in prev}
        print(f'Resume: {len(done_ids)} chunks da lam truoc do -> con {len(sampled) - len(done_ids)}')
    sampled = [s for s in sampled if s[0] not in done_ids]

    done = len(done_ids)
    for b in range(0, len(sampled), args.batch):
        batch = sampled[b:b + args.batch]
        lines = '\n'.join(f'[{j}] {c[:1200]}' for j, (_, c) in enumerate(batch))
        prompt = (f'Bạn là chuyên gia YHCT. Với từng đoạn tài liệu [{0}..{len(batch)-1}], '
                  f'đặt {args.queries_per_chunk} câu hỏi tra cứu thực tế mà câu trả lời nằm '
                  f'trong đoạn đó. Câu hỏi tự nhiên, ngắn, KHÔNG chép nguyên văn, dùng đúng '
                  f'tên cây thuốc trong đoạn (Bả dột, Trạch lan, Cà dột là một cây - viết '
                  f'"Bả dột"). Trả về CHỈ JSON dạng object khóa là số thứ tự đoạn, ví dụ '
                  f'{{"0": ["câu 1", "câu 2"], "1": [...]}}, đủ {len(batch)} khóa.\n\n'
                  f'Các đoạn:\n{lines}\n\nJSON:')
        data = None
        for attempt in range(4):
            try:
                txt = ollama_chat(prompt, args.ollama_model).strip()
                txt = re.sub(r'^```(?:json)?\s*|\s*```$', '', txt, flags=re.S)
                data = json.loads(txt)
                if isinstance(data, list):
                    data = {str(j): v for j, v in enumerate(data)}
                break
            except Exception as e:
                print(f'  retry {attempt+1} batch {b//args.batch}: {e}')
                time.sleep(3)
        if data is None:
            print(f'  Bỏ qua batch {b//args.batch} (4 lần thất bại)')
            continue
        for j, (gidx, chunk) in enumerate(batch):
            qs = data.get(str(j), []) if isinstance(data, dict) else []
            if isinstance(qs, str):
                qs = [qs]
            for q in qs[:args.queries_per_chunk]:
                if isinstance(q, str) and q.strip():
                    out.append({'query': q.strip(), 'chunk_id': gidx, 'chunk': chunk})
        done += len(batch)
        print(f'  {done}/{len(sampled)} chunks -> {len(out)} queries')
        if done % (args.batch * 20) == 0:
            with open(GEN_FILE + '.partial', 'w', encoding='utf-8') as f:
                json.dump(out, f, ensure_ascii=False, indent=1)
            print(f'  [checkpoint] đã lưu tạm {len(out)} cặp')

    with open(GEN_FILE, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    if os.path.exists(GEN_FILE + '.partial'):
        os.remove(GEN_FILE + '.partial')
    print(f'Đã lưu {len(out)} cặp vào {GEN_FILE}')
    return out

def build_triples(pairs, chunks):
    """(query, positive chunk) + negative: chunk khác cùng batch training."""
    import unicodedata as _ud
    def _tok(s):
        s = _ud.normalize('NFD', s.lower())
        return {t for t in re.findall(r'[a-z]+', s) if len(t) > 3}
    clean = []
    for p in pairs:
        if _tok(p['query']) & _tok(p['chunk']):
            clean.append(p)
    if len(clean) < 0.5 * len(pairs):
        print(f'  Cảnh báo: chỉ {len(clean)}/{len(pairs)} cặp có token chung - mapping có thể lệch!')
    queries = [p['query'] for p in clean]
    pos = [p['chunk'] for p in clean]
    return queries, pos

def eval_retrieval(model, args):
    with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
        chunks = pickle.load(f)
    qs = [t['query'] for t in test_queries]
    kw = [t['keywords'] for t in test_queries]
    qv = model.encode(qs, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
    cv = model.encode(chunks, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    sim = qv @ cv.T
    rr, hits1, hits5 = 0.0, 0, 0
    for i in range(len(qs)):
        top = np.argsort(-sim[i])[:5]
        scores = [sum(1 for k in kw[i] if k.lower() in chunks[j].lower()) / len(kw[i]) for j in top]
        if scores[0] > 0.2:
            hits1 += 1
        if any(s > 0.2 for s in scores):
            hits5 += 1
            rr += 1.0 / (scores.index(next(s for s in scores if s > 0.2)) + 1)
    n = len(qs)
    print(f'  Precision@1: {hits1/n:.2%} | Precision@5: {hits5/n:.2%} | MRR: {rr/n:.4f}')
    return hits1 / n

def train(args, pairs):
    from sentence_transformers import SentenceTransformer, losses, models
    from torch.utils.data import DataLoader

    base = args.base
    print(f'Base model: {base}')
    if base == BASE_MODEL or args.use_sbert_api:
        model = SentenceTransformer(base, device='cuda' if args.device == 'cuda' else 'cpu')
        if base.startswith('BAAI/bge-m3'):
            model.max_seq_length = 512
    else:
        w = models.Transformer(base, max_seq_length=256)
        p = models.Pooling(w.get_word_embedding_dimension())
        model = SentenceTransformer(modules=[w, p])
    model.to(args.device)

    out_model = os.path.join(SAVE_FOLDER, 'finetuned_' + base.replace('/', '-').lower())
    print(f'  Sẽ lưu vào: {out_model}')

    print(f'  Eval TRƯỚC khi train:')
    eval_retrieval(model, args)

    queries, pos = build_triples(pairs, None)
    print(f'  Cặp train: {len(queries)}')
    from sentence_transformers import InputExample
    dataset = [InputExample(texts=[q, p]) for q, p in zip(queries, pos)]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    loss_fn = losses.MultipleNegativesRankingLoss(model)
    warmup = int(args.epochs * len(loader) * 0.1)

    t0 = time.time()
    model.fit(train_objectives=[(loader, loss_fn)], epochs=args.epochs,
              warmup_steps=warmup, show_progress_bar=True, checkpoint_save_total_limit=1)
    print(f'  Train xong trong {(time.time()-t0)/60:.1f} phút')
    model.save(out_model)
    print(f'  Đã lưu: {out_model}')

    print('  Eval SAU khi train:')
    eval_retrieval(model, args)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen-only', action='store_true')
    ap.add_argument('--train-only', action='store_true')
    ap.add_argument('--ollama-model', default=OLLAMA_MODEL,
                    help='model Ollama local dùng để sinh câu hỏi')
    ap.add_argument('--max-chunks', type=int, default=300)
    ap.add_argument('--queries-per-chunk', type=int, default=2)
    ap.add_argument('--batch', type=int, default=5, help='số chunk mỗi call LLM')
    ap.add_argument('--base', default=BASE_MODEL)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=24)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--use-sbert-api', action='store_true',
                    help='dùng SentenceTransformer API cho base model')
    args = ap.parse_args()

    if not args.train_only:
        pairs = gen_queries(args)
    else:
        with open(GEN_FILE, encoding='utf-8') as f:
            pairs = json.load(f)
        print(f'Đọc {len(pairs)} cặp từ {GEN_FILE}')
    if not args.gen_only:
        train(args, pairs)