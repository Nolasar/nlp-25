import os
import re
import logging
import yaml
import requests
import pandas as pd
from tqdm import tqdm
import nltk
from io import StringIO
from typing import List, Dict, Generator, Tuple, Any
from nltk.stem import SnowballStemmer
from nltk.stem import WordNetLemmatizer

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

class TextProcessor:
    def __init__(self, patterns: Dict[str, str]):
        self.patterns = patterns
        self.stemmer = SnowballStemmer("english")
        self.lemmatizer = WordNetLemmatizer()
        self._ensure_nltk_resources()
        self.token_pattern = re.compile(
            f"({patterns['email']})|"
            f"({patterns['phone']})|"
            f"({patterns['abbreviation']})|"
            f"({patterns['word']})|"
            f"({patterns['punctuation']})"
        )
        self.sent_pattern = re.compile(patterns['sentence_split'])

    def _ensure_nltk_resources(self) -> None:
        try:
            nltk.data.find('corpora/wordnet.zip')
            nltk.data.find('corpora/omw-1.4.zip')
        except LookupError:
            nltk.download('wordnet')
            nltk.download('omw-1.4')

    def segment_sentences(self, text: str) -> List[str]:
        return [s.strip() for s in self.sent_pattern.split(text) if s.strip()]

    def tokenize(self, sentence: str) -> List[str]:
        tokens = []
        for match in self.token_pattern.finditer(sentence):
            group = match.group()
            if group.strip():
                tokens.append(group)
        return tokens

    def process_text(self, text: str) -> List[List[Tuple[str, str, str]]]:
        sentences = self.segment_sentences(text)
        result = []
        for sent in sentences:
            sent_data = []
            tokens = self.tokenize(sent)
            for token in tokens:
                stem = self.stemmer.stem(token)
                lemma = self.lemmatizer.lemmatize(token.lower())
                sent_data.append((token, stem, lemma))
            result.append(sent_data)
        return result

class DataManager:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.base_dir = os.path.join(
            config['output_dir']
        )
        self.processor = TextProcessor(config['regex_patterns'])

    def download_data(self, url: str) -> pd.DataFrame:
        self.logger.info(f"Downloading data from {url}")
        response = requests.get(url)
        response.raise_for_status()
        return pd.read_csv(StringIO(response.text), header=None, names=["class_index", "title", "description"])

    def _format_tsv(self, processed_data: List[List[Tuple[str, str, str]]]) -> str:
        lines = []
        for sentence in processed_data:
            for token, stem, lemma in sentence:
                lines.append(f"{token}\t{stem}\t{lemma}")
            lines.append("") 
        return "\n".join(lines).strip()

    def process_dataset(self, split_name: str, url: str) -> None:
            df = self.download_data(url)
            class_mapping = self.config['class_mapping']
            
            split_dir = os.path.join(self.base_dir, split_name)
            
            self.logger.info(f"Processing {split_name} dataset with {len(df)} records")

            # Replaced manual logging with tqdm progress bar
            for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {split_name}"):
                class_name = class_mapping.get(row['class_index'], "Unknown")
                save_dir = os.path.join(split_dir, class_name)
                os.makedirs(save_dir, exist_ok=True)

                text_content = f"{row['title']}. {row['description']}"
                processed_text = self.processor.process_text(text_content)
                tsv_content = self._format_tsv(processed_text)

                file_path = os.path.join(save_dir, f"{idx}.tsv")
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(tsv_content)

def main() -> None:
    config = load_config("config.yaml")
    logger = setup_logger(config['log_file'])
    
    manager = DataManager(config, logger)

    try:
        manager.process_dataset("train", config['data_urls']['train'])
        manager.process_dataset("test", config['data_urls']['test'])
        logger.info("Processing completed successfully")
    except Exception as e:
        logger.exception(f"An error occurred: {e}")
        raise

if __name__ == "__main__":
    main()