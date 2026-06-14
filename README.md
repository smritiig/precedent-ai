# Precedent AI

Retrieval-Augmented Legal Case Discovery & Analysis for labor-law precedent research.

Precedent AI is an LLM course group project that combines semantic retrieval, keyword retrieval, and LLM-based analysis to help users explore relevant labor-law precedents. The system retrieves similar cases, summarizes court opinions, compares decision prediction with and without RAG, and evaluates generated summaries using an LLM-as-judge approach.

## Features

- Hybrid legal precedent search using semantic embeddings and BM25 keyword retrieval
- Streamlit web interface for legal case research
- RAG-based legal analysis using retrieved court opinion excerpts
- Decision prediction comparison: baseline LLM vs. retrieved-precedent-enhanced LLM
- LLM-as-judge evaluation for summary accuracy, completeness, and faithfulness
- Operational metrics including retrieval scores, citation counts, and token usage

## Tech Stack

- Python
- Streamlit
- OpenAI API
- ChromaDB
- BM25 / rank-bm25
- Pandas, NumPy
- Jupyter Notebook

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   └── precedent_ai_final_dataset.csv
├── results/
│   ├── decision_prediction_results.json
│   └── summarization_eval_results.csv
└── notebooks/
    ├── ChromaDB+Embeddings.ipynb
    └── Step3_RAG_Streamlit_final.ipynb
```

## Setup

1. Clone the repository.

```bash
git clone https://github.com/YOUR_USERNAME/precedent-ai.git
cd precedent-ai
```

2. Create and activate a virtual environment.

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Add your OpenAI API key.

Create a `.env` file or enter the key directly in the Streamlit sidebar.

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

5. Generate the embedded chunks file.

Run `notebooks/ChromaDB+Embeddings.ipynb` to generate:

```text
data/precedent_ai_chunks_embedded.csv
```

This file is required by the Streamlit app but may be excluded from GitHub because it can be large and contains generated embeddings.

6. Run the app.

```bash
streamlit run app.py
```

## Evaluation Results

Decision prediction experiment on 30 cases:

- Accuracy without RAG: 53.3%
- Accuracy with RAG: 70.0%
- Improvement: 16.7 percentage points

Summarization quality was evaluated using an LLM-as-judge framework across accuracy, completeness, and faithfulness.

## Notes

This project is for educational and research purposes only. It is not legal advice and should not be used as a substitute for professional legal judgment.

## Team

Team Token Titans — Ayush, Smriti, Suhana
