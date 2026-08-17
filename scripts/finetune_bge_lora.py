# -*- coding: utf-8 -*-
"""
Fine-tune bge-m3 bằng LoRA (phù hợp 6GB VRAM) trên 247 cặp query-chunk.
Train loop thủ công: MNRL + LoRA (r=8), chỉ cập nhật tham số LoRA.
"""
import json, os, pickle, re, time, unicodedata
import numpy as np
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.util import batch_to_device
from peft import LoraConfig, get_peft_model, TaskType

SAVE_FOLDER = 'Saved_Model'
GEN_FILE = 'data/queries_generated.json'
OUT_DIR = os.path.join(SAVE_FOLDER, 'finetuned_baai-bge-m3-lora')

def tok(s):
    s = unicodedata.normalize('NFD', s.lower())
    return {t for t in re.findall(r'[a-z]+', s) if len(t) > 3}

with open(GEN_FILE, encoding='utf-8') as f:
    pairs = json.load(f)
pairs = [p for p in pairs if tok(p['query']) & tok(p['chunk'])]
print(f'Cặp train: {len(pairs)}')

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

def eval_retrieval(model, chunks):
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

with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
    chunks = pickle.load(f)

print('Load bge-m3...')
model = SentenceTransformer('BAAI/bge-m3', device='cuda')
model.max_seq_length = 512
base_model = model[0].auto_model
peft_cfg = LoraConfig(
    task_type=TaskType.FEATURE_EXTRACTION,
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=['query', 'key', 'value', 'dense'],
)
peft_model = get_peft_model(base_model, peft_cfg)
model[0].auto_model = peft_model
print('Trainable:',
      sum(p.numel() for p in model[0].auto_model.parameters() if p.requires_grad) / 1e6,
      'M params')

print('Eval TRƯỚC:')
model.eval()
eval_retrieval(model, chunks)
model.train()

dataset = [InputExample(texts=[p['query'], p['chunk']]) for p in pairs]
loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=model.smart_batching_collate)
loss_fn = losses.MultipleNegativesRankingLoss(model)

optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
trainable = [p for p in model.parameters() if p.requires_grad]
scaler = torch.amp.GradScaler('cuda')
EPOCHS = 3
t0 = time.time()
for ep in range(EPOCHS):
    total = 0.0
    for sentence_features, labels in loader:
        sentence_features = [batch_to_device(f, model.device) for f in sentence_features]
        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            loss = loss_fn(sentence_features, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()
        total += loss.item()
    print(f'  epoch {ep+1}/{EPOCHS} | loss {total/len(loader):.4f} | {time.time()-t0:.0f}s')
print(f'Train xong trong {(time.time()-t0)/60:.1f} phút')

model.eval()
# Merge LoRA vào base model -> lưu thành model đầy đủ (nạp lại bằng SentenceTransformer(path) đơn giản)
model[0].auto_model = peft_model.merge_and_unload()
print('Eval SAU (đã merge LoRA):')
eval_retrieval(model, chunks)

model[0].auto_model.half()  # lưu fp16 để giảm dung lượng (1.1GB thay vì 2.3GB)
model.save_pretrained(OUT_DIR)
print(f'Đã lưu (fp16): {OUT_DIR}')
