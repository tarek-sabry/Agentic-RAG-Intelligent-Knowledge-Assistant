# 🤖 Agentic RAG System

An intelligent Agentic Retrieval-Augmented Generation (RAG) system that plans tasks, selects tools, retrieves relevant information, evaluates retrieved results, and generates source-based answers.

## 📌 Project Overview

This project implements an intelligent AI agent that can understand user questions, create an execution plan, select appropriate tools, retrieve information from a knowledge base, evaluate retrieval quality, and generate grounded answers.

The system also supports mathematical calculations and data analysis through specialized tools.

## 🎯 Key Features

- **Agent Planning:** Automatically analyzes user questions and creates an execution plan.
- **Hybrid Search:** Combines dense vector search and keyword search using Reciprocal Rank Fusion (RRF).
- **Retrieval Evaluation:** Evaluates retrieved chunks as Relevant, Partially Relevant, or Irrelevant.
- **Query Refinement:** Improves search queries when retrieved information is insufficient.
- **Summarization:** Generates concise answers based on retrieved knowledge.
- **Calculation Tool:** Performs mathematical calculations safely.
- **Data Analysis Tool:** Provides statistical analysis of numerical datasets.
- **Source-Based Answers:** Generates answers grounded in the available knowledge base.
- **Streamlit Deployment:** Provides an interactive web interface.

## 🏗️ System Architecture

1. User submits a question.
2. Agent Planner analyzes the task.
3. The agent selects the appropriate tools.
4. Retrieval tools search the knowledge base when needed.
5. Retrieved chunks are evaluated.
6. The query is refined if necessary.
7. The selected tool executes the task.
8. The system generates and displays the final answer.

## 🧰 Technologies Used

- Python
- Streamlit
- Groq API
- OpenAI GPT-OSS-120B
- Sentence Transformers
- BAAI/bge-small-en-v1.5
- NumPy
- Pandas
- BM25
- Dense Vector Search
- Hybrid Retrieval
- Reciprocal Rank Fusion (RRF)

## 📚 Knowledge Base

The system uses three source documents:

- Computer Vision (Szeliski).csv
- Multimodal Deep Learning.docx
- python_tutorial.txt

**Knowledge Base Statistics:**

| Metric | Value |
|---|---:|
| Total Chunks | 5,380 |
| Embedding Dimensions | 384 |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| LLM | openai/gpt-oss-120b |

## 🛠️ Available Tools

| Tool | Description |
|---|---|
| Dense Search | Retrieves semantically similar chunks |
| Keyword Search | Retrieves documents using keyword matching |
| Hybrid Search | Combines dense and keyword retrieval |
| Summarization | Summarizes retrieved information |
| Calculation | Executes mathematical calculations |
| Data Analysis | Performs statistical analysis |

## 📂 Project Structure

```text
Agentic-RAG-System/
│
├── app.py
├── requirements.txt
├── chunks.csv
├── embeddings.npy
├── config.json
├── .env.example
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone 
cd Agentic-RAG-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual `.env` file to GitHub.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

## 🧪 Testing

The system was tested with different task types:

- **Conceptual Question:** Retrieving and explaining the main components of a Convolutional Neural Network (CNN).
- **Mathematical Calculation:** Calculating the average of 85, 90, 75, and 95, producing 86.25.
- **Data Analysis:** Statistical analysis using mean, median, minimum, and maximum.
- **Retrieval Evaluation:** Assessing retrieved information and determining whether sufficient evidence is available.

## 🚀 Future Improvements

- Improve source-level citations and traceability.
- Add more knowledge sources.
- Enhance retrieval evaluation.
- Improve the user interface.
- Deploy the application online.

## 👨‍💻 Author

**Tarek Sabry**

AI & Data Science Enthusiast

---

⭐ If you find this project useful, feel free to explore and contribute.