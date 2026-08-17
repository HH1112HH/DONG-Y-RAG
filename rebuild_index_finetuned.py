# -*- coding: utf-8 -*-
"""rebuild_index_finetuned.py — Encode chunks bằng model bge-m3 finetuned (local) + dựng FAISS.
Xuất : Saved_Model/my_faiss_lora.index (d=1024, IndexFlatIP) + Saved_Model/vecs/finetuned-bge-m3-lora.npy
"""
import os, pickle, time
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

SAVE_FOLDER = 'Saved_Model'
MODEL_PATH = os.path.join(SAVE_FOLDER, 'finetuned_baai-bge-m3-lora')
INDEX_PATH = os.path.join(SAVE_FOLDER, 'my_faiss_lora.index')
VECS_PATH = os.path.join(SAVE_FOLDER, 'vecs', 'finetuned-bge-m3-lora.npy')

with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
    chunks = pickle.load(f)
print(f'Chunks: {len(chunks)}')

model = SentenceTransformer(MODEL_PATH, device='cuda')
model.max_seq_length = 512
print(f'Model: {MODEL_PATH} | max_seq_length={model.max_seq_length} | dim={model.get_sentence_embedding_dimension()}')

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
print(f'Da luu index: dim={idx.d}, ntotal={idx.ntotal} (chunks={len(chunks)})')
print('KHOP CHUNKS ✔' if ok else '!!! LECH SO LUONG !!!')