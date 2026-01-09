import os
import yaml
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
from typing import List, Dict, Any, Tuple
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from tqdm import tqdm

def setup_logger(log_file: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
    )
    return logging.getLogger(__name__)

def load_config(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

class TopicModeler:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.vectorizer = CountVectorizer(stop_words='english', max_features=5000)
        mlflow.set_experiment(config['experiment_name'])

    def prepare_data(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[Any, Any]:
        self.logger.info("Creating Term-Document Matrix...")
        train_text = train_df[1] + " " + train_df[2]
        test_text = test_df[1] + " " + test_df[2]
        
        tf_train = self.vectorizer.fit_transform(train_text)
        tf_test = self.vectorizer.transform(test_text)
        return tf_train, tf_test

    def run_experiments(self, tf_train: Any, tf_test: Any) -> List[Dict]:
        topics_list = sorted(list(set(self.config['lda_params']['topic_range'] + 
                                     [self.config['lda_params']['dataset_classes']])))
        iterations = self.config['lda_params']['iterations']
        all_results = []

        for iters in iterations:
            for n_topics in tqdm(topics_list, desc=f"LDA (iters={iters})"):
                with mlflow.start_run(run_name=f"LDA_T{n_topics}_I{iters}"):
                    lda = LatentDirichletAllocation(
                        n_components=n_topics,
                        max_iter=iters,
                        learning_method='online',
                        random_state=42
                    )
                    
                    lda.fit(tf_train)
                    perplexity = lda.perplexity(tf_test)
                    
                    mlflow.log_params({"n_topics": n_topics, "max_iter": iters})
                    mlflow.log_metric("perplexity", perplexity)
                    
                    feature_names = self.vectorizer.get_feature_names_out()
                    top_words = self._get_top_words(lda, feature_names)
                    
                    result = {
                        "n_topics": n_topics,
                        "iterations": iters,
                        "perplexity": perplexity,
                        "top_words": top_words,
                        "model": lda
                    }
                    all_results.append(result)
                    
        return all_results

    def _get_top_words(self, model: Any, feature_names: np.ndarray) -> Dict[int, List[str]]:
        top_n = self.config['lda_params']['top_n_words']
        topics_dict = {}
        for topic_idx, topic in enumerate(model.components_):
            top_words = [feature_names[i] for i in topic.argsort()[:-top_n - 1:-1]]
            topics_dict[topic_idx] = top_words
        return topics_dict

    def save_probabilities(self, lda: Any, tf_matrix: Any, split_name: str) -> None:
        self.logger.info(f"Calculating probabilities for {split_name}...")
        doc_topic_dist = lda.transform(tf_matrix)
        
        output_dir = self.config['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"{split_name}_probabilities.tsv"
        file_path = os.path.join(output_dir, filename)
        
        df_dist = pd.DataFrame(doc_topic_dist)
        df_dist.to_csv(file_path, sep='\t', index=False, header=False)
        self.logger.info(f"Saved probabilities to {file_path}")

    def save_document_topics(self, lda: Any, tf_matrix: Any, filename: str):
        doc_topic_dist = lda.transform(tf_matrix)
        output_path = os.path.join(self.config['output_dir'])
        os.makedirs(output_path, exist_ok=True)
        
        df_dist = pd.DataFrame(doc_topic_dist)
        df_dist.to_csv(os.path.join(output_path, filename), sep='\t', index=True, header=False)

    def analyze_perplexity(self, results: List[Dict], iters_filter: int):
        filtered = [r for r in results if r['iterations'] == iters_filter]
        x = np.array([r['n_topics'] for r in filtered]).reshape(-1, 1)
        y = np.array([r['perplexity'] for r in filtered])

        best_r2 = -1
        best_degree = 0
        best_pred = None

        for degree in range(1, 5):
            poly = PolynomialFeatures(degree=degree)
            x_poly = poly.fit_transform(x)
            model = LinearRegression().fit(x_poly, y)
            y_pred = model.predict(x_poly)
            r2 = r2_score(y, y_pred)
            
            if r2 > best_r2:
                best_r2 = r2
                best_degree = degree
                best_pred = y_pred

        self.logger.info(f"Best Poly Degree: {best_degree} with R-squared: {best_r2:.4f}")
        self._plot_results(x, y, best_pred, iters_filter)

    def _plot_results(self, x, y, y_pred, iters):
        plt.figure(figsize=(10, 6))
        plt.scatter(x, y, color='red', label='Actual Perplexity')

        sort_idx = x.flatten().argsort()
        plt.plot(x[sort_idx], y_pred[sort_idx], color='blue', label=f'Polynomial Fit (deg)')
        plt.title(f'Perplexity vs Topics (iters={iters})')
        plt.xlabel('Number of Topics')
        plt.ylabel('Perplexity')
        plt.legend()
        
        plot_path = os.path.join(self.config['plot_dir'], f"perplexity_{iters}.png")
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        plt.savefig(plot_path)
        plt.close()

def main() -> None:
    config = load_config("config3-2.yaml")
    logger = setup_logger(config['log_file'])
    
    train_df = pd.read_csv("https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv", header=None)
    test_df = pd.read_csv("https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv", header=None)

    modeler = TopicModeler(config, logger)
    tf_train, tf_test = modeler.prepare_data(train_df, test_df)
    
    results = modeler.run_experiments(tf_train, tf_test)
    
    standard_iters = config['lda_params']['iterations'][1] 
    modeler.analyze_perplexity(results, standard_iters)

    best_res = min(results, key=lambda x: x['perplexity'])
        
    logger.info(f"Best model determined: {best_res['n_topics']} topics (Perplexity: {best_res['perplexity']:.4f})")
    modeler.save_probabilities(best_res['model'], tf_train, "train")

    logger.info("Lab 3.2 execution finished.")

if __name__ == "__main__":
    main()