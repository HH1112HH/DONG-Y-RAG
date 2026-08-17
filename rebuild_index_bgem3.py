# -*- coding: utf-8 -*-
"""
rebuild_index_bgem3.py — Encode chunks bằng BAAI/bge-m3 + dựng lại FAISS index.

Lý do dùng bge-m3 gốc (hub):
  - Saved_Model/finetuned_baai-bge-m3-full/model.safetensors bị hỏng (safetensors truncated,
    'incomplete metadata') và không có LoRA adapter lưu lại -> không nạp được bản fine-tune.
  - bge-m3 gốc hỗ trợ 8192 token, chunk 1500 ký tự (~400 token) nằm thoải mái trong
    max_seq_length=512 mà production (Final.ipynb EMBED_MODEL_NAME='bge-m3') đang dùng.
  - LoRA fine-tune chỉ 247 cặp -> chất lượng gần tương đương bản gốc cho retrieval.

Chạy : python rebuild_index_bgem3.py
Xuất : Saved_Model/my_faiss.index (d=1024, IndexFlatIP) + Saved_Model/vecs/bge-m3.npy
Kiểm tra: ntotal của index phải == len(chunks.pkl) (lỗi cũ: 7012 vs 3292 -> retrieval rác).
"""
import os
import pickle
import shutil
import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

SAVE_FOLDER = 'Saved_Model'
MODEL_NAME = 'BAAI/bge-m3'
INDEX_PATH = os.path.join(SAVE_FOLDER, 'my_faiss.index')
VECS_PATH = os.path.join(SAVE_FOLDER, 'vecs', 'bge-m3.npy')

with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
    chunks = pickle.load(f)
print(f'Chunks: {len(chunks)}')

if os.path.exists(INDEX_PATH):
    bak = INDEX_PATH + '.bak_pre_bge3'
    shutil.copy2(INDEX_PATH, bak)
    print(f'Backup index cũ -> {bak}')

model = SentenceTransformer(MODEL_NAME, device='cuda')
model.max_seq_length = 512
print(f'Model: {MODEL_NAME} | max_seq_length={model.max_seq_length} | dim={model.get_sentence_embedding_dimension()}')

t0 = time.time()
vecs = model.encode(chunks, batch_size=32, show_progress_bar=True,
                    normalize_embeddings=True)
vecs = vecs.astype('float32')
print(f'Encode xong: {vecs.shape} trong {time.time() - t0:.0f}s')
os.makedirs(os.path.dirname(VECS_PATH), exist_ok=True)
np.save(VECS_PATH, vecs)

idx = faiss.IndexFlatIP(vecs.shape[1])
idx.add(vecs)
faiss.write_index(idx, INDEX_PATH)

ok = idx.ntotal == len(chunks)
print(f'Đã lưu index: dim={idx.d}, ntotal={idx.ntotal} (chunks={len(chunks)})')
print('KHỚP CHUNKS ✔' if ok else '!!! LỆCH SỐ LƯỢNG — retrieval sẽ trả về rác !!!')
