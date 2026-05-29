# pyrefly: ignore [missing-import]
from pyvi import ViTokenizer
from app.models.search_model import SearchModel
import pandas as pd
import re

class Pipeline:
    def __init__(self, stopwords, df_papers):
        self.stopwords = stopwords
        self.df_papers = df_papers

    def _preprocessing(self, text):
        text = str(text)

        word_segmented_text = ViTokenizer.tokenize(text)
        word_segmented_text = re.sub(r'[^\w\s.]', '', word_segmented_text)

        words = word_segmented_text.split()

        filtered_words = [word for word in words if word.lower().replace("_", " ") not in self.stopwords]

        return " ".join(filtered_words).replace("_", " ")

    def _convert_id_to_paper(self, id_papers=[]):
        papers = []
        for _id in id_papers:
            row = self.df_papers[self.df_papers['id'] == _id]
            
            if not row.empty:
                title = row['title'].iloc[0] + f' (id: {row['id'].iloc[0]})'
                content = (
                    str(row['content'].iloc[0])[:190] + "..."
                    if not pd.isna(row['content'].iloc[0])
                    else ""
                ) 
                url = row['url'].iloc[0]
                
                papers.append({
                    "title": title,
                    "content": content,
                    "link": url
                })
            else: print('id không tồn tại!', _id)
        return papers

    def search_top_k_similar(self, query: str, search_model: SearchModel, k: int=5):
        clean_query = self._preprocessing(query)
        id_papers = search_model.search_top_k_similar(clean_query, k)
        return self._convert_id_to_paper(id_papers)
