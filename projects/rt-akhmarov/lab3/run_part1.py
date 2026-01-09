import os
import time
import mlflow
import yaml
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Union
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import warnings
from sklearn.exceptions import ConvergenceWarning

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

class ManualMetrics:
    @staticmethod
    def calculate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        classes = np.unique(y_true)
        precision_sum = 0.0
        recall_sum = 0.0
        f1_sum = 0.0
        
        correct = 0
        total = len(y_true)

        for c in classes:
            tp = np.sum((y_pred == c) & (y_true == c))
            fp = np.sum((y_pred == c) & (y_true != c))
            fn = np.sum((y_pred != c) & (y_true == c))
            
            if (y_pred == c).sum() == 0:
                p = 0.0
            else:
                p = tp / (tp + fp)
                
            if (y_true == c).sum() == 0:
                r = 0.0
            else:
                r = tp / (tp + fn)
            
            if (p + r) == 0:
                f1 = 0.0
            else:
                f1 = 2 * p * r / (p + r)
            
            precision_sum += p
            recall_sum += r
            f1_sum += f1
            
            if c == classes[0]:
                pass 
        
        correct = np.sum(y_true == y_pred)
        
        num_classes = len(classes)
        return {
            "accuracy": correct / total,
            "precision": precision_sum / num_classes,
            "recall": recall_sum / num_classes,
            "f1-score": f1_sum / num_classes
        }

class DataLoader:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.base_dir = os.path.join(config['input_dir'])
        self.map = config['class_mapping_reverse']

    def _parse_id(self, doc_id: str) -> int:
        for class_name, idx in self.map.items():
            if class_name.lower() in doc_id.lower():
                return idx
        return -1

    def load_split(self, split_name: str) -> Tuple[np.ndarray, np.ndarray]:
        file_path = os.path.join(self.base_dir, split_name, "vectors.tsv")
        self.logger.info(f"Loading data from {file_path}")
        
        if not os.path.exists(file_path):
             raise FileNotFoundError(f"Vector file not found at {file_path}. Run Lab 2 first.")

        ids = []
        vectors = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                doc_id = parts[0]
                vec = [float(x) for x in parts[1:]]
                
                label = self._parse_id(doc_id)
                if label != -1:
                    ids.append(label)
                    vectors.append(vec)
        
        return np.array(vectors), np.array(ids)

class ExperimentRunner:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.scaler = StandardScaler()
        
        mlflow.set_experiment(config.get('experiment_name', 'Default_Lab3'))
        self.logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")

    def run_kernel_experiments(self, X_train: np.ndarray, y_train: np.ndarray, 
                             X_test: np.ndarray, y_test: np.ndarray) -> None:
        
        self.logger.info("Normalizing data...")
        X_train_norm = self.scaler.fit_transform(X_train)
        X_test_norm = self.scaler.transform(X_test)

        kernels = self.config['experiments']['kernels']
        iterations = self.config['experiments']['iterations']
        
        self.logger.info("Starting Kernel Experiments...")
        
        for kernel in kernels:
            for max_iter in iterations:
                run_name = f"SVM_{kernel}_{max_iter}"
                
                with mlflow.start_run(run_name=run_name):
                    self.logger.info(f"Training {run_name}")
                    
                    mlflow.log_param("kernel", kernel)
                    mlflow.log_param("max_iter", max_iter)
                    mlflow.log_param("stage", "kernel_search")
                    
                    start_time = time.time()
                    clf = SVC(kernel=kernel, max_iter=max_iter, decision_function_shape='ovr', random_state=42)
                    
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=ConvergenceWarning)
                        clf.fit(X_train_norm, y_train)
                    
                    train_time = time.time() - start_time
                    y_pred = clf.predict(X_test_norm)
                    
                    metrics = ManualMetrics.calculate(y_test, y_pred)
                    metrics['train_time'] = train_time
                    
                    mlflow.log_metrics(metrics)
                    
                    # Log Model (Optional)
                    # mlflow.sklearn.log_model(clf, "model")
                    
                    self.logger.info(f"Finished {run_name}: Acc={metrics['accuracy']:.4f}")

    def run_feature_engineering(self, X_train: np.ndarray, y_train: np.ndarray, 
                              X_test: np.ndarray, y_test: np.ndarray) -> None:
        
        cfg = self.config['feature_engineering']
        if not cfg['enabled']:
            return

        self.logger.info("Starting Feature Engineering Experiments (PCA)...")
        
        best_kernel = cfg['best_kernel']
        best_iter = cfg['best_iter']
        components_list = cfg['components']
        
        # Baseline normalization
        X_train_norm = self.scaler.fit_transform(X_train)
        X_test_norm = self.scaler.transform(X_test)
        
        for n_comp in components_list:
            run_name = f"PCA_{n_comp}"
            
            with mlflow.start_run(run_name=run_name):
                mlflow.log_param("kernel", best_kernel)
                mlflow.log_param("max_iter", best_iter)
                mlflow.log_param("pca_components", n_comp)
                mlflow.log_param("stage", "feature_engineering")
                
                self.logger.info(f"Reducing dimensions to {n_comp}...")
                pca = PCA(n_components=n_comp, random_state=42)
                X_train_pca = pca.fit_transform(X_train_norm)
                X_test_pca = pca.transform(X_test_norm)
                
                start_time = time.time()
                clf = SVC(kernel=best_kernel, max_iter=best_iter, decision_function_shape='ovr', random_state=42)
                
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    clf.fit(X_train_pca, y_train)
                
                train_time = time.time() - start_time
                y_pred = clf.predict(X_test_pca)
                
                metrics = ManualMetrics.calculate(y_test, y_pred)
                metrics['train_time'] = train_time
                
                mlflow.log_metrics(metrics)
                
                self.logger.info(f"Finished {run_name}: Acc={metrics['accuracy']:.4f}")

def main() -> None:
    config = load_config("config3-1.yaml")
    logger = setup_logger(config['log_file'])
    
    loader = DataLoader(config, logger)
    runner = ExperimentRunner(config, logger)
    
    try:
        X_train, y_train = loader.load_split("train")
        X_test, y_test = loader.load_split("test")
        
        logger.info(f"Loaded Train: {X_train.shape}, Test: {X_test.shape}")
        
        runner.run_kernel_experiments(X_train, y_train, X_test, y_test)
        runner.run_feature_engineering(X_train, y_train, X_test, y_test)
        
        logger.info("All experiments completed.")
        
    except Exception as e:
        logger.exception(f"An error occurred: {e}")
        raise

if __name__ == "__main__":
    main()