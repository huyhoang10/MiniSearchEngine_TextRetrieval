from app import models
from app.services.pipeline import Pipeline
from app.models.database_model import ChromaDB
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.models.search_model import BM25Model, TFIDFModel, PhoBertModel 
import pickle
import os
from langchain_huggingface import HuggingFaceEmbeddings
import pandas as pd





VIETNAMESE_STOPWORD_PATH=r'.\data\vietnamese_stopwords.txt'
PAPERS_DATA_PATH = r'.\data\papers_data.csv'
TFIDF_INVERTED_INDEX_PATH=r'.\data\tfidf\inverted_dict.pkl'
TFIDF_IDF_PATH=r'.\data\tfidf\idf_dict.pkl'
TFIDF_DOC_NORMS_PATH=r'.\data\tfidf\norms_dict.pkl'

BM25_INDEX_PATH=r'.\data\bm25\bm25_index.pkl'

PHOBERT_PATH = r'.\data\phobert\phobert_finetuned'
VECTOR_DB_PATH = r'.\data\phobert\NLP_vector_db_phobert_finetuned'


models_cache = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    tfidf_inverted_index = pickle.load(open(os.getenv('TFIDF_INVERTED_INDEX')))
    tfidf_idf_dict = pickle.load(open(os.getenv('TFIDF_IDF_DICT')))
    tfidf_doc_norms = pickle.load(open(os.getenv('TFIDF_DOC_NORMS')))

    bm25_inverted_index = pickle.load(open(os.getenv('BM25_INVERTED_INDEX')))
    bm25_idf_dict = pickle.load(open(os.getenv('BM25_IDF_DICT')))
    bm25_doc_norms = pickle.load(open(os.getenv('BM25_DOC_NORMS')))

    phobert_model = pickle.load(open(os.getenv('PHOBERT_MODEL')))
    vector_db = pickle.load(open(os.getenv('VECTOR_DB')))
    # ---- CODE CHẠY KHI START SERVER ----
    print("Đang khởi tạo các model AI nặng vào bộ nhớ...")
    # Thao tác load file pickle hoặc load transformer weights...
    # Giả sử đây là dữ liệu thật sau khi load:
    models_cache["tfidf"] = TFIDFModel(inverted_index=tfidf_inverted_index,
                                        idf_dict=tfidf_idf_dict, doc_norms=tfidf_doc_norms)
    models_cache["bm25"] = BM25Model(inverted_index=bm25_inverted_index,
                                    idf_dict=bm25_idf_dict, doc_norms=bm25_doc_norms)
    models_cache["phobert"] = PhoBertModel(vector_db=vector_db, model=phobert_model)
    
    yield # Hệ thống dừng ở đây và đợi app chạy
    
    # ---- CODE CHẠY KHI TẮT SERVER ----
    print("Đang giải phóng bộ nhớ và đóng các kết nối...")
    models_cache.clear()

# app = FastAPI(lifespan=lifespan)
def load_bm25_index(index_path):
    with open(index_path, "rb") as f:
        data = pickle.load(f)
    return data["bm25_body"], data["bm25_title"], data["doc_ids"]

def initmodels():
    tfidf_inverted_index = pickle.load(open(TFIDF_INVERTED_INDEX_PATH,'rb'))
    tfidf_idf_dict = pickle.load(open(TFIDF_IDF_PATH,'rb'))
    tfidf_doc_norms = pickle.load(open(TFIDF_DOC_NORMS_PATH,'rb'))
    models_cache["tfidf"] = TFIDFModel(inverted_index=tfidf_inverted_index,
                                        idf_dict=tfidf_idf_dict, doc_norms=tfidf_doc_norms)

    bm25_body,bm25_title,doc_ids = load_bm25_index(BM25_INDEX_PATH)
    models_cache["bm25"] = BM25Model(bm25_body=bm25_body,bm25_title=bm25_title,doc_ids=doc_ids)

    phobert_model = HuggingFaceEmbeddings(
        model_name=PHOBERT_PATH,
        encode_kwargs={'batch_size': 512}
    )

    chroma_db = ChromaDB(
        embedding_function=phobert_model,
        persist_directory=VECTOR_DB_PATH,
        collection_name="csv_collection"
    )

    models_cache["phobert"] = PhoBertModel(vector_db=chroma_db, model=phobert_model)
    
stopwords = []
with open(VIETNAMESE_STOPWORD_PATH, 'r', encoding='utf-8') as f:
    stopwords = set([line.strip() for line in f])
df_papers = pd.read_csv(PAPERS_DATA_PATH)
initmodels()
pipeline = Pipeline(stopwords, df_papers)


flag = True
while flag:
    choose = int(input('Nhập lựa chọn: '))
    query = 'đội tuyển bóng đá việt nam'
    result = []
    if choose==1:
        results = pipeline.search_top_k_similar(query=query,search_model=models_cache['tfidf'])
    elif choose==2:
        result = pipeline.search_top_k_similar(query=query,search_model=models_cache['bm25'])
    elif choose==3:
        result = pipeline.search_top_k_similar(query=query,search_model=models_cache['phobert'])
    else:
        flag = False
    if len(results) > 0:
        for paper in results:
            print('-_________________________________')
            print(paper['title'])
            print(paper['content'])
            print(paper['link'])
