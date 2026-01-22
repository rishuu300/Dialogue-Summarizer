from transformers import AutoTokenizer, TFAutoModelForSeq2SeqLM
import tensorflow as tf
from src.config import MODEL_PATH
from src.logger import logger

logger.info("Inference started.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = TFAutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)


@tf.function
def summarize(text: str):
    inputs = tokenizer(text, return_tensors="tf", truncation=True)
    output = model.generate(**inputs, max_length=128)
    return tokenizer.decode(output[0], skip_special_tokens=True)

logger.info("Inference ended.")