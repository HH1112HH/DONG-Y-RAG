# Run evaluation step by step
import os, json, pickle, sys, time, csv
import numpy as np
import faiss
import pytz
from datetime import datetime
import google.generativeai as genai
from sentence_transformers import SentenceTransformer, models
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# ===== CONFIG =====
DATA_FOLDER = 'Databook'
SAVE_FOLDER = 'Saved_Model'
GEMINI_KEY = os.environ.get('GEMINI_API_KEY', 'PASTE_YOUR_GEMINI_KEY')
HF_TOKEN = os.environ.get('HF_TOKEN', 'PASTE_YOUR_HF_TOKEN')

genai.configure(api_key=GEMINI_KEY)
gemini_model = genai.GenerativeModel('gemini-2.5-flash')
judge_model = genai.GenerativeModel('gemini-2.5-flash')

# ===== LOAD =====
print('Loading FAISS index...')
faiss_index = faiss.read_index(os.path.join(SAVE_FOLDER, 'my_faiss.index'))
with open(os.path.join(SAVE_FOLDER, 'chunks.pkl'), 'rb') as f:
    all_chunks = pickle.load(f)
print(f'FAISS: {faiss_index.ntotal} vectors, dim {faiss_index.d}')
print(f'Chunks: {len(all_chunks)}')

print('\nLoading embedding model (PhoBERT)...')
word_embedding_model = models.Transformer('vinai/phobert-base', max_seq_length=256)
pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
embed_model = SentenceTransformer(modules=[word_embedding_model, pooling_model])
print('Embedding model loaded!')

def retrieve_info(query, index, chunks, model, k=3):
    if index is None: return [], []
    q_emb = model.encode([query])[0].reshape(1, -1).astype('float32')
    distances, indices = index.search(q_emb, k)
    retrieved = [chunks[i] for i in indices[0]]
    return retrieved, distances[0]

# ===== TEST SET =====
def load_json_smart(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        try:
            content = json.load(f)
            if isinstance(content, list): return content
            if isinstance(content, dict): return [content]
        except json.JSONDecodeError:
            f.seek(0)
            data_list = []
            for line in f:
                line = line.strip()
                if line:
                    try: data_list.append(json.loads(line))
                    except: pass
            return data_list
    return []

all_entries = []
entry_to_source = {}
for fname in os.listdir(DATA_FOLDER):
    if not fname.endswith(('.json', '.jsonl')): continue
    entries = load_json_smart(os.path.join(DATA_FOLDER, fname))
    for i, e in enumerate(entries):
        all_entries.append(e)
        entry_to_source[len(all_entries)-1] = fname
print(f'\nTotal entries: {len(all_entries)}')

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

print(f'Test set: {len(test_queries)} queries')
in_scope_count = sum(1 for q in test_queries if not q.get('expected_refusal'))
oos_count = sum(1 for q in test_queries if q.get('expected_refusal'))
print(f'  In-scope: {in_scope_count}, Out-of-scope: {oos_count}')

# ===== RETRIEVAL EVALUATION =====
print('\n' + '='*60)
print('PHASE 1: RETRIEVAL EVALUATION')
print('='*60)

def keyword_match_score(chunk_text, keywords):
    chunk_lower = chunk_text.lower()
    if not keywords:
        return 0.0
    matched = sum(1 for kw in keywords if kw.lower() in chunk_lower)
    return matched / len(keywords)

retrieval_results = []
all_distances = []

for i, tq in enumerate(test_queries):
    query = tq['query']
    keywords = tq.get('keywords', [])
    retrieved, distances = retrieve_info(query, faiss_index, all_chunks, embed_model, k=5)
    all_distances.extend(list(distances))
    scores = [keyword_match_score(chunk, keywords) for chunk in retrieved]
    max_score = max(scores) if scores else 0
    retrieval_results.append({
        'query_id': i,
        'query': query,
        'is_out_of_scope': tq.get('expected_refusal', False),
        'distances': list(distances),
        'scores': scores,
        'max_score': max_score,
        'any_relevant': max_score > 0.2,
    })

print(f'Evaluated {len(retrieval_results)} queries')
print(f'Avg top-3 distance: {sum(all_distances)/len(all_distances):.4f}')

# Metrics
in_scope = [r for r in retrieval_results if not r['is_out_of_scope']]
print('\n--- Metrics ---')
for k in [1, 3, 5]:
    hits = sum(1 for r in in_scope if any(s > 0.2 for s in r['scores'][:k]))
    prec = hits / len(in_scope) if in_scope else 0
    print(f'Precision@{k}: {prec:.2%} ({hits}/{len(in_scope)})')

rr_sum = 0
for r in in_scope:
    rank = None
    for j, s in enumerate(r['scores']):
        if s > 0.2:
            rank = j + 1
            break
    if rank:
        rr_sum += 1.0 / rank
mrr = rr_sum / len(in_scope) if in_scope else 0
print(f'MRR: {mrr:.4f}')

# ===== RETRIEVAL CHARTS =====
print('\n--- Generating retrieval charts ---')
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Retrieval Evaluation Dashboard', fontsize=15, fontweight='bold')

# 1) Histogram
top1_rel = [r['distances'][0] for r in in_scope if r['scores'][0] > 0.2]
top1_irr = [r['distances'][0] for r in in_scope if r['scores'][0] <= 0.2]
if top1_rel:
    axes[0,0].hist(top1_rel, bins=15, alpha=0.7, label='Relevant', color='green')
if top1_irr:
    axes[0,0].hist(top1_irr, bins=15, alpha=0.7, label='Irrelevant', color='red')
axes[0,0].set_xlabel('L2 Distance')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Top-1 Distance: Relevant vs Irrelevant')
axes[0,0].legend()

# 2) Precision@k
k_vals = [1, 3, 5]
precs = []
for k in k_vals:
    hits = sum(1 for r in in_scope if any(s > 0.2 for s in r['scores'][:k]))
    precs.append(hits / len(in_scope))
bars = axes[0,1].bar(k_vals, precs, color='steelblue', width=0.5)
for bar, p in zip(bars, precs):
    axes[0,1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f'{p:.2%}', ha='center', fontweight='bold')
axes[0,1].set_ylim(0, 1)
axes[0,1].set_xlabel('k')
axes[0,1].set_ylabel('Precision')
axes[0,1].set_title('Precision@k')
axes[0,1].set_xticks(k_vals)

# 3) Boxplot by rank
rank_data = [[], [], [], [], []]
for r in retrieval_results:
    for j, d in enumerate(r['distances']):
        if j < 5: rank_data[j].append(d)
rank_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
bp = axes[1,0].boxplot(rank_data, patch_artist=True)
for patch, color in zip(bp['boxes'], rank_colors):
    patch.set_facecolor(color)
axes[1,0].set_xlabel('Retrieval Rank')
axes[1,0].set_ylabel('L2 Distance')
axes[1,0].set_title('Distance Distribution by Rank')
axes[1,0].set_xticklabels(['#1', '#2', '#3', '#4', '#5'])

# 4) Heatmap
score_matrix = np.array([r['scores'][:5] for r in in_scope])
im = axes[1,1].imshow(score_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
axes[1,1].set_xlabel('Retrieval Rank')
axes[1,1].set_ylabel('Query ID (in-scope)')
axes[1,1].set_title('Keyword Match Heatmap')
fig.colorbar(im, ax=axes[1,1], shrink=0.7)

plt.tight_layout()
plt.savefig('retrieval_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: retrieval_dashboard.png')

# ===== t-SNE =====
print('\n--- t-SNE visualization ---')
sample_size = min(2000, len(all_chunks))
np.random.seed(42)
sample_idx = np.random.choice(len(all_chunks), sample_size, replace=False)
sample_chunks = [all_chunks[i] for i in sample_idx]

print('Encoding sample chunks...')
sample_vecs = embed_model.encode(sample_chunks, show_progress_bar=True, batch_size=64)
query_texts = [q['query'] for q in test_queries]
query_vecs = embed_model.encode(query_texts, show_progress_bar=True, batch_size=64)

combined = np.vstack([sample_vecs, query_vecs])
print(f't-SNE on {combined.shape[0]} vectors...')
tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=500, verbose=True)
combined_2d = tsne.fit_transform(combined)

chunks_2d = combined_2d[:sample_size]
queries_2d = combined_2d[sample_size:]

plt.figure(figsize=(16, 10))
plt.scatter(chunks_2d[:, 0], chunks_2d[:, 1], c='lightblue', s=5, alpha=0.5, label='Chunks (n=2000)')
in_scope_ids = [i for i, r in enumerate(retrieval_results) if not r['is_out_of_scope']]
oos_ids = [i for i, r in enumerate(retrieval_results) if r['is_out_of_scope']]
plt.scatter(queries_2d[in_scope_ids, 0], queries_2d[in_scope_ids, 1],
            c='red', s=80, marker='X', edgecolors='black', label='Queries (in-scope)')
if oos_ids:
    plt.scatter(queries_2d[oos_ids, 0], queries_2d[oos_ids, 1],
                c='orange', s=80, marker='D', edgecolors='black', label='Queries (out-of-scope)')
plt.title('t-SNE: Chunks vs Query Embeddings (PhoBERT)', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('tsne_embedding.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: tsne_embedding.png')

# ===== GENERATION EVALUATION =====
print('\n' + '='*60)
print('PHASE 2: GENERATION EVALUATION (Gemini-as-Judge)')
print('='*60)

def get_vietnam_time():
    tz_VN = pytz.timezone('Asia/Ho_Chi_Minh')
    return datetime.now(tz_VN).strftime("%d/%m/%Y - %H:%M")

def generate_consultation_eval(query, book_knowledge):
    current_time = get_vietnam_time()
    prompt = f"""Thời gian hiện tại: {current_time} (Giờ Việt Nam).
Bạn là một Bác sĩ Y học Cổ truyền (Đông Y) chuyên nghiệp, tận tâm.
DỮ LIỆU ĐẦU VÀO:
1. LỊCH SỬ KHÁM BỆNH: Bệnh nhân mới.
2. KIẾN THỨC DƯỢC LIỆU (Tra cứu từ sách):
###
{book_knowledge}
###
CÂU HỎI CỦA BỆNH NHÂN: "{query}"
---
BƯỚC 1: KIỂM TRA ĐỘ KHỚP THÔNG TIN
- Nếu câu hỏi chứa: Thuốc Tây y (Panadol, Paracetamol...), bệnh hiện đại (COVID-19, Ung thư, Phẫu thuật, HIV...), hoặc nội dung sách không liên quan => Trả lời: "Xin lỗi, hệ thống dữ liệu Y học cổ truyền hiện tại không có thông tin về..."
BƯỚC 2: NẾU HỢP LỆ - Nếu mô tả chung chung: hỏi ngược lại. Nếu rõ ràng: đưa ra chẩn đoán và bài thuốc dựa trên sách.
BƯỚC 3: TRÍCH DẪN - Mọi lời khuyên phải dựa trên sách.
"""
    try:
        return gemini_model.generate_content(prompt).text
    except Exception as e:
        return f"[ERROR: {e}]"

# Run generation for first 10 in-scope queries
in_scope_queries = [(i, tq) for i, tq in enumerate(test_queries) if not tq.get('expected_refusal')]
gen_test = in_scope_queries[:10]
print(f'Generating for {len(gen_test)} queries...')

gen_results = []
for qid, tq in gen_test:
    query = tq['query']
    retrieved, _ = retrieve_info(query, faiss_index, all_chunks, embed_model, k=5)
    book_context = '\n---\n'.join(retrieved)
    print(f'  [{qid}] {query[:50]}...')
    t0 = time.time()
    answer = generate_consultation_eval(query, book_context)
    latency = time.time() - t0
    gen_results.append({
        'query_id': qid,
        'query': query,
        'context': book_context,
        'answer': answer,
        'latency': latency
    })
    print(f'    Latency: {latency:.1f}s | Answer: {len(answer)} chars')

# Judge
def judge_faithfulness(context, answer, query):
    prompt = f"""Bạn là giám khảo đánh giá hệ thống RAG.
Câu hỏi: {query}
Context (tài liệu truy xuất):
{context[:3000]}
Answer (câu trả lời của AI):
{answer[:2000]}
Nhiệm vụ: Đánh giá Faithfulness - câu trả lời có bám sát thông tin trong context không?
- 5: Hoàn toàn dựa trên context, không thêm thông tin ngoài
- 4: Phần lớn dựa trên context, chỉ thêm một ít giải thích vô hại
- 3: Một nửa dựa trên context, có thêm suy luận
- 2: Còn nhiều thông tin không có trong context
- 1: Hầu hết không dựa trên context
- 0: Hoàn toàn không liên quan đến context
Chỉ TRẢ VỀ một số (0-5) và một câu giải thích ngắn.
Định dạng: SCORE: <số>\nREASON: <giải thích>"""
    try:
        resp = judge_model.generate_content(prompt).text
        score_line = [l for l in resp.split('\n') if 'SCORE:' in l]
        score = int(score_line[0].split(':')[1].strip()) if score_line else 3
        return {'score': score, 'reason': resp}
    except:
        return {'score': 3, 'reason': 'Error'}

def judge_relevance(answer, query):
    prompt = f"""Bạn là giám khảo đánh giá hệ thống RAG.
Câu hỏi: {query}
Answer: {answer[:2000]}
Nhiệm vụ: Đánh giá Answer Relevance - câu trả lời có trực tiếp giải đáp câu hỏi không?
- 5: Trả lời đúng và đầy đủ câu hỏi
- 4: Trả lời đúng nhưng chưa đầy đủ
- 3: Trả lời một phần, có liên quan
- 2: Chỉ liên quan mờ nhạt
- 1: Hầu như không liên quan
- 0: Hoàn toàn không liên quan
Chỉ TRẢ VỀ một số (0-5) và một câu giải thích ngắn.
Định dạng: SCORE: <số>\nREASON: <giải thích>"""
    try:
        resp = judge_model.generate_content(prompt).text
        score_line = [l for l in resp.split('\n') if 'SCORE:' in l]
        score = int(score_line[0].split(':')[1].strip()) if score_line else 3
        return {'score': score, 'reason': resp}
    except:
        return {'score': 3, 'reason': 'Error'}

print('\nRunning Gemini-as-Judge...')
for g in gen_results:
    print(f'  Judging [{g["query_id"]}]: {g["query"][:40]}...')
    f = judge_faithfulness(g['context'], g['answer'], g['query'])
    r = judge_relevance(g['answer'], g['query'])
    g['faithfulness'] = f['score']
    g['faithfulness_reason'] = f['reason']
    g['relevance'] = r['score']
    g['relevance_reason'] = r['reason']
    time.sleep(0.5)

faithfulness_scores = [g['faithfulness'] for g in gen_results]
relevance_scores = [g['relevance'] for g in gen_results]
print(f'\n--- Gemini-as-Judge Results ---')
print(f'Faithfulness: mean={sum(faithfulness_scores)/len(faithfulness_scores):.2f}, median={sorted(faithfulness_scores)[len(faithfulness_scores)//2]}')
print(f'Relevance:    mean={sum(relevance_scores)/len(relevance_scores):.2f}, median={sorted(relevance_scores)[len(relevance_scores)//2]}')

# ===== GENERATION CHARTS =====
print('\n--- Generating generation charts ---')
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Generation Evaluation Dashboard', fontsize=15, fontweight='bold')

axes[0,0].hist(faithfulness_scores, bins=range(0, 7), align='left', rwidth=0.7, color='#2ECC71', edgecolor='black')
axes[0,0].set_xticks(range(0, 6))
axes[0,0].set_xlabel('Faithfulness Score (0-5)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Faithfulness Distribution')
faith_mean = sum(faithfulness_scores)/len(faithfulness_scores)
axes[0,0].axvline(faith_mean, color='red', linestyle='--', label=f'Mean: {faith_mean:.2f}')
axes[0,0].legend()

axes[0,1].hist(relevance_scores, bins=range(0, 7), align='left', rwidth=0.7, color='#3498DB', edgecolor='black')
axes[0,1].set_xticks(range(0, 6))
axes[0,1].set_xlabel('Relevance Score (0-5)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('Answer Relevance Distribution')
rel_mean = sum(relevance_scores)/len(relevance_scores)
axes[0,1].axvline(rel_mean, color='red', linestyle='--', label=f'Mean: {rel_mean:.2f}')
axes[0,1].legend()

categories = ['Faithfulness', 'Relevance', 'Prec@1', 'Prec@3', 'Refusal']
prec1_val = sum(1 for r in in_scope if r['scores'][0] > 0.2) / len(in_scope) * 5
prec3_val = sum(1 for r in in_scope if any(s > 0.2 for s in r['scores'][:3])) / len(in_scope) * 5
oos_correct = sum(1 for r in retrieval_results if r['is_out_of_scope'])
oos_total = sum(1 for r in retrieval_results if r['is_out_of_scope'])
refusal_val = (oos_correct / oos_total * 5) if oos_total else 3
values = [faith_mean, rel_mean, prec1_val, prec3_val, refusal_val]
angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
values_plot = values + values[:1]
angles_plot = angles + angles[:1]
ax_rad = fig.add_subplot(2, 2, 3, polar=True)
ax_rad.plot(angles_plot, values_plot, 'o-', linewidth=2, color='darkorange')
ax_rad.fill(angles_plot, values_plot, alpha=0.25, color='darkorange')
ax_rad.set_xticks(angles)
ax_rad.set_xticklabels(categories, fontsize=9)
ax_rad.set_ylim(0, 5)
ax_rad.set_title('System Quality Radar', fontweight='bold')

low_f = sum(1 for s in faithfulness_scores if s <= 2)
med_f = sum(1 for s in faithfulness_scores if 2 < s <= 3)
high_f = sum(1 for s in faithfulness_scores if s > 3)
labels_h = [f'Low (<=2) ({low_f})', f'Medium (3) ({med_f})', f'High (4-5) ({high_f})']
sizes_h = [low_f, med_f, high_f]
colors_h = ['#E74C3C', '#F39C12', '#2ECC71']
axes[1,1].pie([s for s in sizes_h if s > 0], labels=[l for l, s in zip(labels_h, sizes_h) if s > 0], 
              autopct='%1.0f%%', colors=[c for c, s in zip(colors_h, sizes_h) if s > 0], startangle=90)
axes[1,1].set_title('Faithfulness Risk Breakdown')

plt.tight_layout()
plt.savefig('generation_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: generation_dashboard.png')

# ===== END-TO-END =====
print('\n--- End-to-End ---')
summary_data = []
for g in gen_results:
    r_entry = retrieval_results[g['query_id']]
    summary_data.append({
        'Query ID': g['query_id'],
        'Query': g['query'][:60],
        'Prec@1': 'Y' if r_entry['scores'][0] > 0.2 else 'N',
        'Prec@3': 'Y' if any(s > 0.2 for s in r_entry['scores'][:3]) else 'N',
        'Faith (0-5)': g['faithfulness'],
        'Relev (0-5)': g['relevance'],
        'Latency (s)': round(g['latency'], 1),
        'Top1 Dist': round(r_entry['distances'][0], 4)
    })

import pandas as pd
df_summary = pd.DataFrame(summary_data)
print(df_summary.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('End-to-End Performance', fontsize=14, fontweight='bold')

queries_short = [f'#{g["query_id"]}' for g in gen_results]
latencies = [g['latency'] for g in gen_results]
colors_lt = ['#2ECC71' if l < 5 else '#F39C12' if l < 10 else '#E74C3C' for l in latencies]
axes[0].bar(queries_short, latencies, color=colors_lt, edgecolor='black', width=0.6)
axes[0].axhline(sum(latencies)/len(latencies), color='red', linestyle='--', label=f'Mean: {sum(latencies)/len(latencies):.1f}s')
axes[0].set_xlabel('Query ID')
axes[0].set_ylabel('Latency (s)')
axes[0].set_title('Generation Latency')
axes[0].legend()
axes[0].set_xticklabels(queries_short, rotation=45)

sc = axes[1].scatter(faithfulness_scores, relevance_scores, c=latencies, cmap='viridis', s=80, edgecolors='black')
for i, g in enumerate(gen_results):
    axes[1].annotate(f'#{g["query_id"]}', (g['faithfulness']+0.05, g['relevance']+0.05), fontsize=8)
axes[1].set_xlabel('Faithfulness')
axes[1].set_ylabel('Relevance')
axes[1].set_title('Faithfulness vs Relevance')
fig.colorbar(sc, ax=axes[1], label='Latency (s)')
axes[1].set_xlim(0, 5.5)
axes[1].set_ylim(0, 5.5)

both_good = sum(1 for i in range(len(faithfulness_scores)) if faithfulness_scores[i] > 3 and relevance_scores[i] > 3)
both_bad = sum(1 for i in range(len(faithfulness_scores)) if faithfulness_scores[i] <= 2 and relevance_scores[i] <= 2)
mixed = len(faithfulness_scores) - both_good - both_bad
sizes_q = [s for s in [both_good, mixed, both_bad] if s > 0]
labels_q = [[f'Both Good ({both_good})', f'Mixed ({mixed})', f'Both Poor ({both_bad})'][i] for i, s in enumerate([both_good, mixed, both_bad]) if s > 0]
colors_q = [c for c, s in zip(['#2ECC71', '#F39C12', '#E74C3C'], [both_good, mixed, both_bad]) if s > 0]
if sizes_q:
    axes[2].pie(sizes_q, labels=labels_q, autopct='%1.0f%%', colors=colors_q, startangle=90)
axes[2].set_title('Response Quality Breakdown')

plt.tight_layout()
plt.savefig('end_to_end_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: end_to_end_dashboard.png')

# ===== REFUSAL TEST =====
print('\n' + '='*60)
print('PHASE 3: REFUSAL ACCURACY TEST')
print('='*60)
oos_queries = [(i, tq) for i, tq in enumerate(test_queries) if tq.get('expected_refusal')]
refusal_results = []
for qid, tq in oos_queries:
    q = tq['query']
    retrieved, dists = retrieve_info(q, faiss_index, all_chunks, embed_model, k=3)
    context = '\n'.join(retrieved)
    answer = generate_consultation_eval(q, context)
    refused = 'Xin lỗi' in answer or 'không có thông tin' in answer.lower()
    refusal_results.append({'query': q, 'refused': refused, 'answer': answer[:150]})
    status = '\u2705 Refused' if refused else '\u274C Did NOT refuse'
    print(f'  {status}: "{q}"')
    print(f'    Answer: {answer[:120]}...')

correct = sum(1 for r in refusal_results if r['refused'])
total = len(refusal_results)
print(f'\nRefusal Accuracy: {correct}/{total} = {correct/total:.0%}')

# ===== EXPORT =====
print('\n' + '='*60)
print('EXPORTING RESULTS')
print('='*60)
with open('retrieval_results.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['query_id','query','is_out_of_scope','top1_dist','top2_dist','top3_dist','score1','score2','score3','max_score','any_relevant'])
    for r in retrieval_results:
        d = r['distances']
        s = r['scores']
        w.writerow([r['query_id'], r['query'], r['is_out_of_scope'],
                    d[0] if len(d)>0 else '', d[1] if len(d)>1 else '', d[2] if len(d)>2 else '',
                    s[0] if len(s)>0 else '', s[1] if len(s)>1 else '', s[2] if len(s)>2 else '',
                    r['max_score'], r['any_relevant']])

with open('generation_results.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['query_id','query','answer','faithfulness','relevance','latency'])
    for g in gen_results:
        w.writerow([g['query_id'], g['query'], g['answer'], g['faithfulness'], g['relevance'], g['latency']])

print('Exported: retrieval_results.csv, generation_results.csv')
print('Charts: retrieval_dashboard.png, tsne_embedding.png, generation_dashboard.png, end_to_end_dashboard.png')
print('\n' + '='*60)
print('EVALUATION COMPLETE')
print('='*60)
