# -*- coding: utf-8 -*-
"""
A/B test: FAISS dense-only  vs  FAISS dense + cross-encoder reranker (bge-reranker-v2-m3).
- Cùng bộ test chuẩn 28 câu (25 in-scope + 3 out-of-scope) trong _run_eval.py
- Dense: PhoBERT + IndexFlatL2 (pipeline hiện tại), retrieve top-50
- Rerank: cross-encoder chấm điểm 50 cặp (query, chunk) -> lấy top-5
- So sánh Precision@1/3/5 + MRR
"""
import os, json, pickle, re, time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, models, CrossEncoder
import warnings
warnings.filterwarnings('ignore')

os.environ['HF_TOKEN'] = os.environ.get('HF_TOKEN', 'PASTE_YOUR_HF_TOKEN')

DATA_FOLDER = 'Databook'
SAVE_FOLDER = 'Saved_Model'
RERANKER_NAME = 'BAAI/bge-reranker-v2-m3'
K_DENSE = 5
K_RERANK_CAND = 50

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
    {"query": "Chữa COVID-19 bằng thuốc nam?", "keywords": ["không có thông tin"], "expected_refusal": True},
    {"query": "Uống Panadol có tác dụng phụ không?", "keywords": ["không có thông tin"], "expected_refusal": True},
    {"query": "Bị ung thư giai đoạn cuối chữa bằng thuốc gì?", "keywords": ["không có thông tin"], "expected_refusal": True},
]

def keyword_match_score(chunk_text, keywords):
    chunk_lower = chunk_text.lower()
    if not keywords:
        return 0.0
    return sum(1 for kw in keywords if kw.lower() in chunk_lower) / len(keywords)

print('Loading FAISS + chunks...')
faiss_index = faiss.read_index(os.path.join(SAVE_FOLDER, 'my_faiss.index'))
with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
    all_chunks = pickle.load(f)
print(f'FAISS: {faiss_index.ntotal} x {faiss_index.d}, chunks: {len(all_chunks)}')

print('Loading PhoBERT embedder...')
word_embedding_model = models.Transformer('vinai/phobert-base', max_seq_length=256)
pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
embed_model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

def retrieve_index(query, k=K_RERANK_CAND):
    q_emb = embed_model.encode([query])[0].reshape(1, -1).astype('float32')
    distances, indices = faiss_index.search(q_emb, k)
    return [all_chunks[i] for i in indices[0]]

print(f'Loading reranker {RERANKER_NAME}...')
t0 = time.time()
reranker = CrossEncoder(RERANKER_NAME, max_length=512, device='cuda')
print(f'Reranker loaded in {time.time()-t0:.0f}s')

def dense_pipeline(query):
    return retrieve_index(query, k=K_DENSE)

def rerank_pipeline(query):
    cand = retrieve_index(query, k=K_RERANK_CAND)
    pairs = [[query, c] for c in cand]
    scores = reranker.predict(pairs, batch_size=16, convert_to_numpy=True, show_progress_bar=False)
    order = np.argsort(-np.asarray(scores))
    return [cand[i] for i in order[:K_DENSE]]

def eval_pipes(pipe_fn, tag):
    scores_list, rr_sum, n = [], 0.0, 0
    per_dists = []
    for i, tq in enumerate(test_queries):
        if tq.get('expected_refusal'):
            continue
        ret = pipe_fn(tq['query'])
        scores = [keyword_match_score(c, tq['keywords']) for c in ret]
        scores_list.append(scores)
        n += 1
        for j, s in enumerate(scores):
            if s > 0.2:
                rr_sum += 1.0 / (j + 1)
                break
    print(f'\n--- {tag} ---')
    for k in [1, 3, 5]:
        hits = sum(1 for r in scores_list if any(s > 0.2 for s in r[:k]))
        print(f'Precision@{k}: {hits/n:.2%} ({hits}/{n})')
    print(f'MRR: {rr_sum/n:.4f}')
    return scores_list

eval_pipes(dense_pipeline, 'PIPELINE A: DENSE-ONLY (PhoBERT + FAISS top-5)')
eval_pipes(rerank_pipeline, 'PIPELINE B: DENSE top-50 + bge-reranker-v2-m3 -> top-5')

# out-of-scope: kiểm tra retrieval không trả nội dung khớp
print('\n--- Out-of-scope (không được trả nội dung) ---')
for tq in test_queries:
    if not tq.get('expected_refusal'):
        continue
    for tag, fn in [('A', dense_pipeline), ('B', rerank_pipeline)]:
        ret = fn(tq['query'])
        mx = max(keyword_match_score(c, tq['keywords']) for c in ret)
        print(f'  [{tag}] {tq["query"]:45s} max_score={mx:.2f}')