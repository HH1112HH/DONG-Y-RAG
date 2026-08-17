# -*- coding: utf-8 -*-
"""
So sánh các embedding model trên cùng bộ test chuẩn (25 in-scope + 3 OOS).
Model: phobert-base (hiện tại), bkai vietnamese-bi-encoder, keepitreal/vietnamese-sbert, BAAI/bge-m3.
Mỗi model: (a) dense top-5; (b) dense top-50 + bge-reranker-v2-m3 -> top-5.
Metric: Precision@1/3/5, MRR.
"""
import os, json, pickle, time
import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer, models, CrossEncoder
import warnings
warnings.filterwarnings('ignore')

os.environ['HF_TOKEN'] = os.environ.get('HF_TOKEN', 'PASTE_YOUR_HF_TOKEN')
SAVE_FOLDER = 'Saved_Model'
RERANKER_NAME = 'BAAI/bge-reranker-v2-m3'
K_DENSE = 5
K_CAND = 50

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
    c = chunk_text.lower()
    return sum(1 for kw in keywords if kw.lower() in c) / len(keywords) if keywords else 0.0

with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
    all_chunks = pickle.load(f)
print(f'Chunks: {len(all_chunks)}')

def make_index(vecs, cfg):
    if cfg['normalize']:
        faiss.normalize_L2(vecs)
    if cfg['metric'] == 'l2':
        idx = faiss.IndexFlatL2(vecs.shape[1])
    else:
        idx = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs.astype('float32'))
    return idx

def load_model(cfg):
    if cfg['type'] == 'modules':
        w = models.Transformer(cfg['name'], max_seq_length=cfg.get('max_len', 256))
        p = models.Pooling(w.get_word_embedding_dimension())
        return SentenceTransformer(modules=[w, p])
    return SentenceTransformer(cfg['name'], device='cuda', model_kwargs=None)

MODELS = [
    {'tag': 'phobert-l2', 'name': 'vinai/phobert-base', 'type': 'modules', 'normalize': False, 'metric': 'l2', 'max_len': 256},
    {'tag': 'bkai-bi-encoder', 'name': 'bkai-foundation-models/vietnamese-bi-encoder', 'type': 'hub', 'normalize': True, 'metric': 'ip'},
    {'tag': 'vietnamese-sbert', 'name': 'keepitreal/vietnamese-sbert', 'type': 'hub', 'normalize': True, 'metric': 'ip'},
    {'tag': 'bge-m3', 'name': 'BAAI/bge-m3', 'type': 'hub', 'normalize': True, 'metric': 'ip', 'max_len': 512, 'fp16': True},
]

import gc
print('Encoding chunks for all models (cache trong Saved_Model/vecs)...')
chunk_vecs = {}
for cfg in MODELS:
    cache = os.path.join(SAVE_FOLDER, 'vecs', cfg['tag'] + '.npy')
    if os.path.exists(cache):
        chunk_vecs[cfg['tag']] = np.load(cache)
        print(f'  {cfg["tag"]}: load cache ({chunk_vecs[cfg["tag"]].shape})')
        continue
    t0 = time.time()
    model = load_model(cfg)
    model.to('cuda')
    if cfg.get('fp16'):
        model.half()
    vecs = model.encode(all_chunks, batch_size=16, show_progress_bar=False,
                        normalize_embeddings=cfg.get('normalize', False))
    vecs = vecs.astype('float32')
    chunk_vecs[cfg['tag']] = vecs
    np.save(cache, vecs)
    print(f'  {cfg["tag"]}: {vecs.shape} encoded in {time.time()-t0:.0f}s')

print()
import gc as _gc
for cfg in MODELS:
    tag = cfg['tag']
    _gc.collect()
    torch.cuda.empty_cache()

    idx = make_index(chunk_vecs[tag].copy(), cfg)
    model = load_model(cfg)
    model.to('cuda')
    if cfg.get('fp16'):
        model.half()

    print(f'===== {tag} (dense) =====')
    results_dense = []
    for tq in test_queries:
        if tq.get('expected_refusal'):
            continue
        qv = model.encode([tq['query']], normalize_embeddings=cfg['normalize'])[0].reshape(1, -1).astype('float32')
        D, I = idx.search(qv, K_DENSE)
        cand = [all_chunks[i] for i in I[0]]
        results_dense.append([keyword_match_score(c, tq['keywords']) for c in cand])
    rr = 0.0
    for k in [1, 3, 5]:
        hits = sum(1 for r in results_dense if any(s > 0.2 for s in r[:k]))
        print(f'  Precision@{k}: {hits/25:.2%} ({hits}/25)')
    for r in results_dense:
        for j, s in enumerate(r):
            if s > 0.2:
                rr += 1.0 / (j + 1)
                break
    print(f'  MRR: {rr/25:.4f}')

    print(f'===== {tag} + reranker (CPU) =====')
    reranker = CrossEncoder(RERANKER_NAME, max_length=512, device='cpu')
    results_rerank = []
    for tq in test_queries:
        if tq.get('expected_refusal'):
            continue
        qv = model.encode([tq['query']], normalize_embeddings=cfg['normalize'])[0].reshape(1, -1).astype('float32')
        D, I = idx.search(qv, K_CAND)
        cand = [all_chunks[i] for i in I[0]]
        scores = reranker.predict([[tq['query'], c] for c in cand], batch_size=8, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        top = [cand[i] for i in order[:K_DENSE]]
        results_rerank.append([keyword_match_score(c, tq['keywords']) for c in top])
    del reranker, model, idx
    _gc.collect()
    torch.cuda.empty_cache()
    rr = 0.0
    for k in [1, 3, 5]:
        hits = sum(1 for r in results_rerank if any(s > 0.2 for s in r[:k]))
        print(f'  Precision@{k}: {hits/25:.2%} ({hits}/25)')
    for r in results_rerank:
        for j, s in enumerate(r):
            if s > 0.2:
                rr += 1.0 / (j + 1)
                break
    print(f'  MRR: {rr/25:.4f}')
    print()