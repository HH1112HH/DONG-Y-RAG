# -*- coding: utf-8 -*-
"""Rebuild FAISS index bằng model đã fine-tune (finetuned_vietnamese-sbert)."""
import os, pickle, time, shutil
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

SAVE_FOLDER = 'Saved_Model'
MODEL_PATH = os.path.join(SAVE_FOLDER, 'finetuned_vietnamese-sbert')
INDEX_PATH = os.path.join(SAVE_FOLDER, 'my_faiss.index')
VECS_PATH = os.path.join(SAVE_FOLDER, 'vecs', 'finetuned-vietnamese-sbert.npy')

with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
    chunks = pickle.load(f)
print(f'Chunks: {len(chunks)}')

if os.path.exists(INDEX_PATH):
    shutil.copy2(INDEX_PATH, INDEX_PATH + '.bak_bgem3')
    print(f'Backup index cũ -> {INDEX_PATH}.bak_bgem3')

model = SentenceTransformer(MODEL_PATH, device='cuda')
t0 = time.time()
vecs = model.encode(chunks, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
vecs = vecs.astype('float32')
np.save(VECS_PATH, vecs)
print(f'Encode xong: {vecs.shape} trong {time.time()-t0:.0f}s')

idx = faiss.IndexFlatIP(vecs.shape[1])
idx.add(vecs)
faiss.write_index(idx, INDEX_PATH)
print(f'Đã lưu index mới: dim={idx.d}, ntotal={idx.ntotal} -> {INDEX_PATH}')
