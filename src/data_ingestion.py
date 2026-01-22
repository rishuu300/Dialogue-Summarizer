from datasets import load_dataset

dataset = load_dataset("knkarthick/samsum")
dataset.save_to_disk("data/samsum")