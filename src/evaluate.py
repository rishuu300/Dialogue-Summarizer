import evaluate
from transformers import AutoTokenizer, TFAutoModelForSeq2SeqLM
from datasets import load_from_disk
from src.config import MODEL_PATH
from src.logger import logger


metric = evaluate.load("rouge")

logger.info("Evaluation Started.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = TFAutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
dataset = load_from_disk("src/data/samsum")
data = dataset["test"].select(range(50))


preds, refs = [], []


for sample in data:
    inputs = tokenizer(sample["dialogue"], return_tensors="tf", truncation=True)
    summary_ids = model.generate(**inputs, max_length=128)
    pred = tokenizer.decode(summary_ids[0], skip_special_tokens=True)


preds.append(pred)
refs.append(sample["summary"])

logger.info("Evaluation Ended.")
print(metric.compute(predictions=preds, references=refs))