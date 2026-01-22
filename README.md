# End-to-End Dialogue Summarization System

## TensorFlow + Keras (Production-Ready, Upgraded)

This is a **full TensorFlow/Keras conversion** of the previous project, with  **all requested upgrades** :

✅ TensorFlow + Keras backend
✅ FLAN-T5
✅ Optimized for low-GPU / CPU
✅ FastAPI production service
✅ Docker-ready structure

---

## Tech Stack

* TensorFlow 2.x + Keras
* Hugging Face Transformers (TF models)
* Hugging Face Datasets
* ROUGE (evaluation)
* FastAPI (deployment)
* Docker (production)

---

## Project Structure

```bash
dialogue_summarizer/
│
├── data/
│
├── src/
│   ├── config.py
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── train_tf.py
│   ├── evaluate_tf.py
│   └── inference_tf.py
│
├── api/
│   └── app.py
│
├── Dockerfile
├── requirements.txt
└── README.md
```

### ⚙️ Setup Virtual Environment
```bash
uv init
uv venv
.venv\Scripts\activate
```

### ⚙️ Setup

```bash
git clone https://github.com/rishuu300/Dialogue-Summarizer.git
cd dialogue-summarizer
uv add -r requirements.txt
```

---

### ▶️ Run API

```bash
uvicorn api.app:app --reload
```

---

### 📌 Example Request

```json
POST /summarize
{
  "text": "Customer: My internet is not working..."
}
```

---

### 📊 Evaluation

* ROUGE-1
* ROUGE-2
* ROUGE-L

---

### 🎯 Use Cases

* Customer support summarization
* Meeting & chat summarization
* Knowledge-grounded summaries

---