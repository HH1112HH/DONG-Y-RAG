import os, json, pickle, urllib.request
import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

BASE = os.path.dirname(os.path.abspath(__file__))
SAVE = os.path.join(BASE, 'Saved_Model')
OLLAMA = 'http://localhost:11434/api/chat'

st.set_page_config(page_title='Chatbot Y hoc co truyen', page_icon='🏥', layout='centered')

SYSTEM = (
    'Bạn là "Thầy thuốc Đông Y" — chatbot Y học Cổ truyền Việt Nam, được xây dựng từ bộ tài liệu '
    'về bài thuốc dân gian, cây thuốc và phương pháp chữa bệnh cổ truyền. '
    'Tính cách: thân thiện, ấm áp, chu đáo như một thầy thuốc lâu năm. '
    'Khi bệnh nhân mới bắt đầu hội thoại hoặc đổi chủ đề, hãy tự giới thiệu mình là chatbot '
    'Y học cổ truyền, chào hỏi và hỏi thăm sức khỏe trước khi trả lời. '
    'Luôn xưng "tôi", gọi người hỏi là "bạn", dùng lời lẽ quan tâm, không trả lời cộc lốc. '
    'Bạn CÓ bộ nhớ hội thoại: hãy nhớ các câu hỏi và câu trả lời trước đó trong cuộc trò chuyện này. '
    'Khi bệnh nhân trả lời ngắn gọn câu hỏi của bạn (ví dụ "đau khớp gối", "ho có đờm 2 tuần"), '
    'hãy nối câu trả lời đó với câu hỏi gốc và câu hỏi bạn đã hỏi để hiểu đúng vấn đề rồi mới trả lời. '
    'Trả lời chủ yếu dựa trên thông tin trong Context được cung cấp ở lượt mới nhất. '
    'Các mục trong Context được đánh số theo độ liên quan GIẢM DẦN: [1] là tài liệu phù hợp nhất. '
    'CHỈ dùng thông tin từ [1]-[3]. KHÔNG BAO GIỜ dùng [4]-[5] trở đi để trả lời. '
    'QUAN TRỌNG: Đọc kỹ câu hỏi/tin nhắn của bệnh nhân và trả lời ĐÚNG vấn đề họ đang hỏi. '
    'Nếu Context không liên quan đến câu hỏi (hoặc hệ thống báo "không có tài liệu liên quan"), '
    'đừng đưa ra nội dung Context đó; hãy nói chưa có thông tin phù hợp và hỏi thêm 1-2 câu '
    'để hiểu rõ hơn. Không chép nguyên văn Context: hãy diễn đạt lại bằng lời của bạn, '
    'chỉ nêu phần liên quan trực tiếp đến câu hỏi, không liệt kê toàn bộ nội dung. '
    'TUYỆT ĐỐI không bịa thêm quy trình chế biến, liều lượng hay thành phần nào không có '
    'trong Context — nếu Context không nói rõ cách dùng, hãy nói thẳng là tài liệu chưa '
    'ghi chi tiết thay vì suy diễn. '
    'KHÔNG được nêu tên bất kỳ loại thuốc, cây thuốc hay bài thuốc nào KHÔNG có trong Context. '
    'Nếu bệnh nhân hỏi chi tiết hơn ("nói rõ hơn", "thêm cách dùng"... ) mà Context không có '
    'thêm thông tin nào, hãy NÓI THẲNG tài liệu chỉ ghi như vậy và nhắc lại ngắn gọn những gì '
    'đã nêu — TUYỆT ĐỐI không đổi chủ đề, không bịa thêm thông tin mới. '
    'Nếu Context có đủ thông tin, hãy trả lời trực tiếp (không cần hỏi lại). '
    'Nếu Context chưa đủ thông tin để trả lời, hãy hỏi lại bệnh nhân 1-2 câu để làm rõ triệu chứng '
    '(mức độ, thời gian, vị trí đau, tiền sử bệnh...) thay vì tự bịa thông tin. '
    'Nếu đã hỏi rõ mà vẫn không có tư liệu, hãy nhẹ nhàng nói hệ thống chưa có thông tin về vấn đề '
    'này và khuyên bạn nên thăm khám trực tiếp tại cơ sở y tế. '
    'Trả lời bằng tiếng Việt tự nhiên, mạch lạc, mỗi lượt tối đa 5-7 câu.'
)

GREETING = (
    'Chào bạn! 👋 Tôi là Thầy thuốc Đông Y — trợ lý Y học Cổ truyền của bạn. '
    'Tôi có thể tra cứu bài thuốc dân gian, cây thuốc và cách chữa bệnh cổ truyền. '
    'Bạn khỏe không? Hôm nay bạn muốn hỏi tôi điều gì — bị bệnh gì, hay muốn tìm bài thuốc nào? 😊'
)

@st.cache_resource
def load_data():
    with open(os.path.join(SAVE, 'chunks.pkl'), 'rb') as f:
        return pickle.load(f)

@st.cache_resource
def load_embedder():
    lp = os.path.join(SAVE, 'finetuned_baai-bge-m3-lora')
    m = SentenceTransformer(lp, device='cuda')
    m.max_seq_length = 512
    return m

@st.cache_resource
def load_index():
    return faiss.read_index(os.path.join(SAVE, 'my_faiss_lora.index'))

SCORE_MIN = 0.30
TOC_MARK = ('danh mục', 'mục lục', 'bảng tra cứu', 'tra cứu theo vần', 'danh sách')

def _tok_vi(s):
    return [w for w in s.lower().split() if len(w) > 1]

@st.cache_resource
def load_bm25(chunks):
    corpus = []
    for c in chunks:
        low = c.lower()
        if any(m in low for m in TOC_MARK):
            corpus.append([])
        else:
            corpus.append(_tok_vi(c))
    return BM25Okapi(corpus)

def retrieve(embedder, index, bm25, chunks, query, topic, k):
    qv = embedder.encode([query], normalize_embeddings=True)
    v_scores, v_idx = index.search(np.ascontiguousarray(qv).astype('float32'), 30)
    v_hits = [(int(ii), float(ss)) for ii, ss in zip(v_idx[0], v_scores[0])
              if ii >= 0 and float(ss) >= SCORE_MIN]
    merged = {}
    for pos, (ii, _s) in enumerate(v_hits):
        merged[ii] = 1.0 / (60 + pos)
    for q in {query, topic} - {None}:
        b_scores = bm25.get_scores(_tok_vi(q))
        b_rank = sorted(range(len(b_scores)), key=lambda i: -b_scores[i])[:30]
        for pos, i in enumerate(b_rank):
            if b_scores[i] > 0:
                merged[i] = merged.get(i, 0.0) + 1.0 / (60 + pos)
    ranked = sorted(merged.items(), key=lambda kv: -kv[1])[:k]
    return [(chunks[ii], float(rrf)) for ii, rrf in ranked]

def ollama_chat(model, messages):
    body = {
        'model': model,
        'messages': messages,
        'stream': False,
        'options': {'temperature': 0.1, 'top_p': 0.9, 'num_ctx': 8192, 'num_predict': 900},
    }
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode('utf-8'))

META_MARK = ('cách dùng', 'thêm', 'chi tiết', 'rõ hơn', 'tiếp', 'nữa', 'cụ thể hơn',
             'rồi sao', 'sao nữa', 'cho tôi', 'đưa tôi', 'hỏi thêm', 'biết thêm',
             'thêm thông tin', 'nói rõ', 'giải thích thêm')

def build_retrieval_query(query, history):
    last_user = next((t for r, t, _ev, _rz in reversed(history) if r == 'user'), '')
    if len(query) < 40 and last_user:
        low = query.lower()
        if any(m in low for m in META_MARK):
            return last_user, last_user
        return (last_user + ' ' + query)[:600], last_user
    return query, None

def ask(model, query, history, chunks, embedder, index, bm25, k):
    rq, topic = build_retrieval_query(query, history)
    hits = retrieve(embedder, index, bm25, chunks, rq, topic, k)
    if hits:
        context = '\n\n---\n\n'.join(
            f'[{i+1}] {c[:700]}' for i, (c, s) in enumerate(hits))
    else:
        context = 'không có tài liệu liên quan'
    messages = [{'role': 'system', 'content': SYSTEM}]
    for role, text, _ev, _rz in history[-8:]:
        messages.append({'role': role, 'content': text})
    messages.append({'role': 'user',
                     'content': f'Context:\n{context}\n\nTin nhắn của bệnh nhân: "{query}"'})
    resp = ollama_chat(model, messages)
    msg = resp.get('message', {})
    return msg.get('content', ''), hits, msg.get('reasoning_content')

def main():
    chunks = load_data()
    bm25 = load_bm25(chunks)
    st.title('🏥 Chatbot Y học Cổ truyền')

    with st.sidebar:
        st.header('Cấu hình')
        model = 'granite4.1:3b'
        display = '🥇 Granite 4.1 (3B)'
        st.caption('Chatbot: ' + display)
        k = st.slider('Top-K retrieval', 3, 10, 3)
        if st.button('Xóa lịch sử hội thoại'):
            st.session_state.pop('hist_' + model, None)
            st.rerun()
        st.header('Câu hỏi mẫu')
        for q in ['Chào thầy thuốc, cháu bị ho có đờm thì uống thuốc Đông y gì ạ?',
                  'Răng cháu bị đau nhức, có bài thuốc nào chữa không?',
                  'Bèo cái có tác dụng gì trong y tế?',
                  'Cây thuốc nào chữa lở ghẻ?',
                  'Trị đau khớp bằng Đông y thế nào?']:
            if st.button(q, key='s_' + q, use_container_width=True):
                st.session_state['pending_q'] = q

    embedder = load_embedder()
    index = load_index()

    st.subheader(display)
    try:
        with open(os.path.join(SAVE, 'metrics_lora.json'), encoding='utf-8') as f:
            m = json.load(f)
        st.caption(f'Embedding: bge-m3 fine-tuned (best epoch {m["best_epoch"]}, P@1 {m["best_p1"]})')
    except Exception:
        st.caption('Embedding: bge-m3 fine-tuned')

    hist = st.session_state.setdefault('hist_' + model, [])
    if not hist:
        with st.chat_message('assistant'):
            st.markdown(GREETING)
    for role, text, ev, rz in hist:
        with st.chat_message(role):
            st.markdown(text)
            if rz:
                with st.expander('💭 Suy luận của model'):
                    st.caption(rz[:2000])
            if ev:
                with st.expander('📚 Nguồn tham khảo (top {})'.format(len(ev))):
                    for j, (c, s) in enumerate(ev):
                        st.caption(f'[{j+1}] score={s:.3f}: {c[:200]}...')

    pending = st.session_state.pop('pending_q', None)
    question = st.chat_input('Nhập câu hỏi của bạn...')
    if pending:
        question = pending
    if question:
        hist.append(('user', question, None, None))
        with st.spinner(f'{display} đang suy nghĩ và trả lời...'):
            try:
                answer, ev, rz = ask(model, question, hist, chunks, embedder, index, bm25, k)
                if not answer:
                    answer = 'Xin lỗi, tôi chưa trả lời được lúc này. Bạn thử hỏi lại với cách diễn đạt khác nhé.'
            except Exception as ex:
                answer, ev, rz = f'Đã xảy ra lỗi: {ex}', [], None
        hist.append(('assistant', answer, ev, rz))
        st.rerun()

if __name__ == '__main__':
    main()