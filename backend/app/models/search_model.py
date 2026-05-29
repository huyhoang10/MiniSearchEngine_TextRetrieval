from abc import ABC, abstractmethod
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from app.models.database_model import VectorDB
from collections import Counter, defaultdict
from operator import itemgetter
import math

class SearchModel(ABC):
    @abstractmethod
    def search_top_k_similar(self, query, top_k=5) -> list[int]:
        pass
    
class TFIDFModel(SearchModel):
    def __init__(self, inverted_index, idf_dict, doc_norms):
        self.inverted_index = inverted_index
        self.idf_dict = idf_dict
        self.doc_norms = doc_norms
        
    def search_top_k_similar(self, query, top_k=5) -> list[int]:

        tokens = query.split()
        if not tokens:
            return []

        # 2. Tính toán vector TF-IDF cho query
        token_counts = Counter(tokens)
        token_weights = {}
        sum_sq_q = 0

        for token in set(tokens):
            if token in self.idf_dict:
                # TF (tần suất trong query) * IDF (từ mô hình đã train)
                tf_q = token_counts[token]
                w_tq = tf_q * self.idf_dict[token]
                token_weights[token] = w_tq
                sum_sq_q += w_tq**2

        norm_q = math.sqrt(sum_sq_q)
        if norm_q == 0:
            print("Không tìm thấy từ khóa này trong dữ liệu bài báo.")
            return []

        # 3. Tính Dot Product (Tích vô hướng) dựa trên Inverted Index
        doc_scores = defaultdict(float)
        for token, w_tq in token_weights.items():
            if token in self.inverted_index:
                for doc_id, tf_d in self.inverted_index[token]:
                    # Trọng số của từ trong văn bản: w_td = tf_d * idf
                    w_td = tf_d * self.idf_dict[token]
                    doc_scores[doc_id] += w_tq * w_td

        # 4. Tính Cosine Similarity và sắp xếp kết quả
        final_results = []
        for doc_id, dot_product in doc_scores.items():
            # Cosine Similarity = DotProduct / (Norm_Query * Norm_Doc)
            score = dot_product / (norm_q * self.doc_norms[doc_id])
            final_results.append((doc_id, score))

        # Sắp xếp giảm dần theo score
        final_results.sort(key=itemgetter(1), reverse=True)
        
        return [doc_id for doc_id, score in final_results[:top_k]]

    
class BM25Model(SearchModel):
    def __init__(
        self,
        bm25_body,
        bm25_title,
        doc_ids,
        k1: float = 1.2,
        b: float = 0.75,
        w_title: float = 2.0
    ):
        self.bm25_body = bm25_body
        self.bm25_title = bm25_title
        self.doc_ids = doc_ids
        self.w_title = w_title
        
        self.bm25_body.k1 = k1
        self.bm25_title.k1 = k1
        self.bm25_body.b = b
        self.bm25_title.b = b

    def _calculate_scores(self, tokens) -> np.ndarray:
        return (self.w_title * self.bm25_title.get_scores(tokens) 
                + self.bm25_body.get_scores(tokens))

    def search_top_k_similar(self, query, k: int = 5) -> list[int]:
        tokens = query.strip().split()
        scores = self._calculate_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:k]
        top_idx = np.atleast_1d(top_idx)
        return [int(self.doc_ids[int(i)]) for i in top_idx]


class PhoBertModel(SearchModel):
    def __init__(self, vector_db: VectorDB, model):
        self.vector_db = vector_db
        self.model = model

    def search_top_k_similar(self, query, top_k=5) -> list[int]:
        return self.vector_db.search_top_k_similar(query, k=5)
        
        