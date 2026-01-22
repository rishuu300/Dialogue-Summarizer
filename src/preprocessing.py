from transformers import AutoTokenizer
from datasets import load_from_disk
from src.config import MODEL_NAME
from src.logger import logger


def preprocess():
    logger.info("Preprocessing started")
    
    logger.info("Loading dataset and tokenizer.")
    
    dataset = load_from_disk("src/data/samsum")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    logger.info("Loaded dataset and tokenzier.")


    def tokenize(batch):
        logger.info("tokenize started.")
        
        model_inputs = tokenizer(
        batch["dialogue"],
        max_length=512,
        truncation=True,
        padding="max_length"
    )


        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
            batch["summary"],
            max_length=128,
            truncation=True,
            padding="max_length"
        )


        model_inputs["labels"] = labels["input_ids"]
        
        logger.info("tokenize ended successfully.")
        return model_inputs


    tokenized = dataset.map(tokenize, batched=True)
    tokenized.set_format(type="tensorflow")
    
    logger.info("Preprocessing ended successfully.")
    return tokenized