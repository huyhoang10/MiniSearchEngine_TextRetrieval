# 🔍 Vietnamese News Mini Search Engine (Information Retrieval)

> **Hệ thống truy xuất thông tin bài báo tiếng Việt đa phương pháp:** So sánh và đánh giá hiệu năng giữa phương pháp truyền thống (TF-IDF, BM25) và Học sâu Ngôn ngữ (PhoBERT Finetuned + Vector Database).

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-121011?style=for-the-badge&logo=chainlink&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

## 📸 Demo Preview

<!-- TODO: Chèn hình ảnh GIF hoặc Ảnh chụp màn hình giao diện Streamlit Demo tại đây -->
![Streamlit Demo Interface](/assets/ui_demo1.png)
![Streamlit Demo Interface](/assets/ui_demo2.png)

---

## 🎯 Tổng quan Bài toán & Mục tiêu

Trong bài toán **Truy xuất thông tin (Information Retrieval - IR)** cho báo chí tiếng Việt, thách thức lớn nằm ở việc xử lý đặc thù đa từ/ngữ nghĩa phức tạp, sự chênh lệch độ dài văn bản và bài toán so khớp từ khóa (*Vocabulary Mismatch*). 

Dự án này nghiên cứu, triển khai và đánh giá chéo **3 phương pháp tiếp cận cốt lõi** trên tập dữ liệu tin tức báo chí trực tuyến (*Vietnamese Online News Dataset*):
1. **TF-IDF + Cosine Similarity:** Mô hình biểu diễn tần suất từ truyền thống.
2. **BM25 (Probabilistic Ranking):** Mô hình xếp hạng xác suất có chuẩn hóa độ dài tài liệu và tùy chỉnh trọng số tiêu đề (*Field-based Weighting*).
3. **PhoBERT-base Finetuned (Dense Retrieval):** Mô hình Transformer thuần Việt được tinh chỉnh biểu diễn không gian ngữ nghĩa sâu (*Semantic Search*), kết hợp **Chroma Vector Database** và kỹ thuật **Recursive Chunking**.

---

## 📊 Dữ liệu & Quy trình Gán nhãn Bán Tự Động

* **Nguồn dữ liệu:** [Vietnamese Online News Dataset trên Kaggle](https://www.kaggle.com/datasets/haitranquangofficial/vietnamese-online-news-dataset/data) (~184,539 bài báo thuộc 10 chủ đề chính: *Thế giới, Thể thao, Xã hội, Pháp luật, Thời sự, Kinh doanh, Giải trí, Sức khỏe, Đời sống, Giáo dục*).
* **Gán nhãn Bán tự động (Semi-supervised Query Labeling):**
  Để tạo tập dữ liệu đánh giá thực tế mà không tốn công sức dán nhãn thủ công, dự án tích hợp **Ollama (Llama 3)** đóng vai người dùng để sinh ra các câu truy vấn tự nhiên ($5 - 10$ từ) tương ứng với từng bài viết.
* **Tiền xử lý Tiếng Việt (Preprocessing):**
  * Tách từ tiếng Việt bằng **PyVi** (`ViTokenizer`).
  * Chuẩn hóa chữ thường (Lowercasing), xóa ký tự đặc biệt.
  * Loại bỏ từ dừng bằng bộ từ vựng [Vietnamese Stopwords (GitHub)](https://github.com/stopwords/vietnamese-stopwords)..

<!-- TODO: Chèn sơ đồ Pipeline tiền xử lý dữ liệu tại đây -->
![Data Preprocessing Pipeline](/assets/data_processing_pipeline.png)

---

## ⚙️ Kiến trúc Mô hình & Điểm sáng Kỹ thuật

### 1. TF-IDF & Cosine Similarity (Sparse Retrieval Baseline)
* Đánh giá mức độ quan trọng của từ khóa kết hợp điều chỉnh trọng số riêng cho tiêu đề: $\text{Weight}_{\text{title}} = 5.0$, $\text{Weight}_{\text{body}} = 1.0$.
* Đo lường độ tương đồng góc giữa Vector truy vấn và Vector tài liệu trong không gian đa chiều.

### 2. BM25Okapi (Probabilistic Ranking)
* Tối ưu hóa hiện tượng bão hòa tần suất từ ($k_1 = 1.5$) và phạt độ dài văn bản ($b = 0.75$).
* **Doc-level Field-based Weighting:** Kết hợp phân tách chỉ mục tiêu đề ($BM25_{\text{title}}$) và nội dung ($BM25_{\text{body}}$):
  $$\text{Score}_{\text{total}} = 2.0 \times \text{Score}_{\text{title}} + \text{Score}_{\text{body}}$$

### 3. PhoBERT Finetuned + Chroma Vector Database (Dense Retrieval)
* **Fine-tuning Strategy:** Tinh chỉnh mô hình `vinai/phobert-base` bằng thư viện `Sentence-Transformers` với hàm tổn thất **MultipleNegativesRankingLoss** (xem các mẫu khác trong batch là negative samples).
* **Chunking & Storage:** Sử dụng `RecursiveCharacterTextSplitter` (chunk_size=500, chunk_overlap=50) để cắt nhỏ văn bản, chuyển thành Vector 768 chiều và lưu trữ trên **ChromaDB**.

<!-- TODO: Chèn sơ đồ Pipeline PhoBERT Retrieval tại đây -->
![PhoBERT Pipeline](/assets/vectordb_pipeline.png)
![PhoBERT Pipeline](/assets/query_search_pipeline.png)

---

## 📈 Đánh giá & So sánh Hiệu năng

Hệ thống được đánh giá chéo trên tập kiểm thử độc lập gồm các chỉ số chuẩn mực trong IR: **Precision@5**, **MRR@5** (Mean Reciprocal Rank), và **NDCG@5** (Normalized Discounted Cumulative Gain).

| Mô hình | Precision@5 | MRR@5 | NDCG@5 | Đánh giá tổng quan |
| :--- | :---: | :---: | :---: | :--- |
| **TF-IDF + Cosine** | 0.174 | 0.755 | 0.784 | Tốc độ nhanh, phụ thuộc khớp từ khóa chính xác. |
| **BM25Okapi (Best)** | **0.183** | **0.840** | **0.859** | **Hiệu quả nhất**, tối ưu xuất sắc các từ khóa hiếm và thực thể tên riêng. |
| **PhoBERT Finetuned** | 0.151 | 0.646 | 0.674 | Hiểu ngữ cảnh tốt nhưng dễ bị nhiễu bởi thuật ngữ hiếm/từ phủ định. |

<!-- TODO: Chèn biểu đồ biểu thị so sánh 3 mô hình (P@5, MRR@5, NDCG@5) tại đây -->
![Model Comparison Chart](/assets/model_comparision_chart.png)

### 💡 Phân tích Kỹ thuật:
* **BM25 vượt trội** nhờ khả năng match chính xác các thực thể tên riêng (như tên người, sự kiện, địa danh trong báo chí) và cơ chế tính trọng số tiêu đề hợp lý.
* **PhoBERT** thể hiện ưu thế ở các truy vấn tìm kiếm theo ý nghĩa/bối cảnh (không trùng từ khóa), nhưng gặp hạn chế (*Vocabulary Mismatch/Out-of-Vocabulary*) khi xử lý các từ viết tắt hoặc thực thể cực hiếm do giới hạn tập finetune nhỏ.

---

## 🛠️ Công nghệ Sử dụng

* **Language & Core:** Python 3.9+, PyTorch, Hugging Face Transformers, Sentence-Transformers.
* **NLP & Preprocessing:** PyVi, LangChain (`langchain_text_splitters`).
* **Vector Store & Indexing:** ChromaDB, `rank_bm25`, Scikit-learn.
* **Labeling & LLM Integration:** Ollama (Llama 3).
* **Frontend Web App:** Streamlit.

---

## 👥 Đội ngũ Thực hiện & Giảng viên Hướng dẫn

* **Giảng viên hướng dẫn:** ThS. Đoàn Minh Trí
* **Sinh viên thực hiện (Khóa 2025 – 2026):**
  * **Ngô Huy Hoàng** – MSSV: 23110220 
  * **Sử Thanh Lộc** – MSSV: 23110371
  * **Hồng Phước Hòa** – MSSV: 23110370

*Đồ án môn học: Xử lý Ngôn ngữ Tự nhiên (NLP) – Khoa Công nghệ Thông tin, Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE).*