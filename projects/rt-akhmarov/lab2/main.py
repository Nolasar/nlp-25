import os
import re
import logging
import yaml
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO
from typing import List, Dict, Any, Tuple, Optional
from tqdm import tqdm
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

def setup_logger(log_file: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

class VectorMath:
    @staticmethod
    def cosine_distance(v1: np.ndarray, v2: np.ndarray) -> float:
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 == 0 or norm_v2 == 0:
            return 1.0
        similarity = dot_product / (norm_v1 * norm_v2)
        return 1.0 - similarity

class TextProcessor:
    def __init__(self):
        self.sent_pattern = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=[.?!])\s+')
        self.token_pattern = re.compile(r'\w+')

    def segment_sentences(self, text: str) -> List[str]:
        return [s.strip() for s in self.sent_pattern.split(text) if s.strip()]

    def tokenize(self, text: str) -> List[str]:
        return [t.lower() for t in self.token_pattern.findall(text)]

    def prepare_corpus(self, df: pd.DataFrame) -> List[List[str]]:
        corpus = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Tokenizing corpus"):
            text = f"{row['title']} {row['description']}"
            sentences = self.segment_sentences(text)
            for sent in sentences:
                tokens = self.tokenize(sent)
                if tokens:
                    corpus.append(tokens)
        return corpus

class ModelManager:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.model: Optional[Word2Vec] = None

    def train(self, sentences: List[List[str]]) -> None:
        params = self.config['w2v_params']
        self.logger.info("Starting Word2Vec training...")
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=params['vector_size'],
            window=params['window'],
            min_count=params['min_count'],
            workers=params['workers'],
            epochs=params['epochs']
        )
        self.logger.info("Training completed")

    def get_vector(self, word: str) -> np.ndarray:
        if self.model and word in self.model.wv:
            return self.model.wv[word]
        return np.zeros(self.config['w2v_params']['vector_size'])

    def visualize_clusters(self, target_words: List[str], output_path: str) -> None:
        if not self.model:
            return

        words_to_plot = []
        labels = []
        colors = []

        color_map = ['red', 'blue', 'green', 'purple', 'orange']

        for idx, target in enumerate(target_words):
            if target not in self.model.wv:
                continue
            
            similar = self.model.wv.most_similar(target, topn=10)
            group_words = [target] + [w for w, _ in similar]
            
            for w in group_words:
                words_to_plot.append(self.model.wv[w])
                labels.append(w)
                colors.append(color_map[idx % len(color_map)])

        pca = PCA(n_components=2)
        result = pca.fit_transform(np.array(words_to_plot))

        plt.figure(figsize=(12, 8))
        plt.scatter(result[:, 0], result[:, 1], c=colors)

        for i, word in enumerate(labels):
            plt.annotate(word, xy=(result[i, 0], result[i, 1]))

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.title("Word Embedding Semantic Clusters (PCA)")
        plt.savefig(output_path)
        plt.close()
        self.logger.info(f"Visualization saved to {output_path}")

class DocumentVectorizer:
    def __init__(self, processor: TextProcessor, model: ModelManager):
        self.processor = processor
        self.model = model

    def vectorize_document(self, text: str) -> np.ndarray:
        sentences = self.processor.segment_sentences(text)
        sent_vectors = []

        for sent in sentences:
            tokens = self.processor.tokenize(sent)
            word_vectors = [self.model.get_vector(t) for t in tokens if t in self.model.model.wv]
            
            if word_vectors:
                sent_mean = np.mean(word_vectors, axis=0)
                sent_vectors.append(sent_mean)
        
        if sent_vectors:
            return np.mean(sent_vectors, axis=0)
        
        return np.zeros(self.model.config['w2v_params']['vector_size'])

class DataHandler:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.base_dir = os.path.join(config['project_name'])

    def download_data(self, url: str) -> pd.DataFrame:
        self.logger.info(f"Downloading data from {url}")
        response = requests.get(url)
        response.raise_for_status()
        return pd.read_csv(StringIO(response.text), header=None, names=["class_index", "title", "description"])

    def save_vectors(self, vectors: List[Tuple[str, np.ndarray]], split_name: str) -> None:
        output_dir = os.path.join(self.base_dir, self.config['output_dir'], split_name)
        os.makedirs(output_dir, exist_ok=True)
        
        file_path = os.path.join(output_dir, "vectors.tsv")
        self.logger.info(f"Saving vectors to {file_path}")
        
        with open(file_path, 'w', encoding='utf-8') as f:
            for doc_id, vec in vectors:
                vec_str = "\t".join(map(str, vec.tolist()))
                f.write(f"{doc_id}\t{vec_str}\n")

def main() -> None:
    config = load_config("config.yaml")
    logger = setup_logger(config['log_file'])
    
    data_handler = DataHandler(config, logger)
    processor = TextProcessor()
    model_manager = ModelManager(config, logger)

    try:
        train_df = data_handler.download_data(config['data_urls']['train'])
        corpus = processor.prepare_corpus(train_df)
        
        model_manager.train(corpus)
        
        plot_path = os.path.join("projects", config['project_name'], config['plot_dir'], "embeddings.png")
        model_manager.visualize_clusters(config['visualization']['target_words'], plot_path)
        
        w1, w2 = "computer", "system"
        if w1 in model_manager.model.wv and w2 in model_manager.model.wv:
            v1 = model_manager.get_vector(w1)
            v2 = model_manager.get_vector(w2)
            dist = VectorMath.cosine_distance(v1, v2)
            logger.info(f"Manual Cosine Distance between '{w1}' and '{w2}': {dist:.4f}")

        test_df = data_handler.download_data(config['data_urls']['test'])
        doc_vectorizer = DocumentVectorizer(processor, model_manager)
        
        results = []
        class_mapping = config['class_mapping']

        logger.info("Vectorizing train set...")
        for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Vectorizing"):
            text = f"{row['title']} {row['description']}"
            vector = doc_vectorizer.vectorize_document(text)
            
            class_name = class_mapping.get(row['class_index'], "unknown").lower()
            doc_id = f"{class_name}_{idx}"
            
            results.append((doc_id, vector))

        data_handler.save_vectors(results, "train")

        logger.info("Vectorizing test set...")
        for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Vectorizing"):
            text = f"{row['title']} {row['description']}"
            vector = doc_vectorizer.vectorize_document(text)
            
            class_name = class_mapping.get(row['class_index'], "unknown").lower()
            doc_id = f"{class_name}_{idx}"
            
            results.append((doc_id, vector))

        data_handler.save_vectors(results, "test")
        logger.info("Processing completed successfully")

    except Exception as e:
        logger.exception(f"An error occurred: {e}")
        raise

if __name__ == "__main__":
    main()