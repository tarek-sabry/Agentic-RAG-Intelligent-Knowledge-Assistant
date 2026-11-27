# 🤖 Agentic RAG – Intelligent Knowledge Assistant

An intelligent Agentic Retrieval-Augmented Generation (RAG) system that autonomously plans tasks, selects tools, retrieves relevant information, evaluates results, and generates knowledge-grounded answers.

## 📌 Project Overview

This project implements an AI-powered agent that goes beyond traditional RAG systems by introducing an agentic workflow.

Instead of simply retrieving documents and generating responses, the agent analyzes each user query, determines the task type, selects the appropriate tools, evaluates retrieved information, and executes the required workflow.

The system supports knowledge-based question answering, mathematical calculations, and data analysis through an interactive Streamlit application.

## ✨ Key Features

- **Agent Planning:** Analyzes user queries and creates an execution plan.
- **Dynamic Tool Selection:** Selects the appropriate tools based on the task.
- **Hybrid Retrieval:** Combines semantic search and keyword search.
- **Retrieval Evaluation:** Classifies retrieved chunks as Relevant, Partially Relevant, or Irrelevant.
- **Query Refinement:** Refines search queries when retrieved information is insufficient.
- **Summarization:** Generates concise answers based on retrieved knowledge.
- **Calculation Tool:** Performs mathematical calculations.
- **Data Analysis Tool:** Supports statistical analysis of numerical data.
- **Grounded Responses:** Generates answers using retrieved knowledge and identifies insufficient information.
- **Interactive Interface:** Built with Streamlit.

## 🏗️ System Architecture

The system follows an agentic workflow:

1. **User Query:** Receives a question or task.
2. **Agent Planner:** Understands the query and determines the required steps.
3. **Tool Selection:** Selects the appropriate tools.
4. **Information Retrieval:** Retrieves relevant knowledge using hybrid search when needed.
5. **Retrieval Evaluation:** Evaluates the relevance of retrieved chunks.
6. **Query Refinement:** Improves the search query when necessary.
7. **Tool Execution:** Executes summarization, calculation, or data analysis.
8. **Final Answer:** Generates and displays the result.

## 🔍 Retrieval Pipeline

The retrieval system combines:

- **Dense Search:** Semantic similarity using sentence embeddings.
- **Keyword Search:** Lexical matching using BM25.
- **Hybrid Search:** Combines retrieval results using Reciprocal Rank Fusion (RRF).

### Retrieval Evaluation

Retrieved chunks are classified into three categories:

| Category | Description |
|---|---|
| Relevant | Directly supports the user's question |
| Partially Relevant | Contains useful information related to the question |
| Irrelevant | Does not provide useful information |

The agent uses retrieval evaluation to decide whether the available information is sufficient to generate an answer.

## 🧰 Available Tools

| Tool | Purpose |
|---|---|
| Dense Search | Semantic information retrieval |
| Keyword Search | Keyword-based information retrieval |
| Hybrid Search | Combines dense and keyword retrieval |
| Summarization | Summarizes retrieved information |
| Calculation | Performs mathematical operations |
| Data Analysis | Calculates statistical measures |

## 📚 Knowledge Base

The knowledge base contains three source documents:

1. Computer Vision (Szeliski).csv
2. Multimodal Deep Learning.docx
3. python_tutorial.txt

### Knowledge Base Statistics

| Metric | Value |
|---|---:|
| Total Chunks | 5,380 |
| Embedding Dimensions | 384 |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Language Model | openai/gpt-oss-120b |

## 🛠️ Technologies & Libraries

- Python
- Streamlit
- Groq API
- GPT-OSS-120B
- Sentence Transformers
- BAAI/bge-small-en-v1.5
- NumPy
- Pandas
- BM25
- Reciprocal Rank Fusion (RRF)
- Python AST for safe mathematical expression evaluation

## 📂 Project Structure

```text
Agentic-RAG-Intelligent-Knowledge-Assistant/
│
├── Agentic RAG System/
│   ├── app.py
│   ├── requirements.txt
│   ├── chunks.csv
│   ├── embeddings.npy
│   ├── config.json
│   ├── .env.example
│   └── .gitignore
│
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/tarek-sabry/Agentic-RAG-Intelligent-Knowledge-Assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd Agentic-RAG-Intelligent-Knowledge-Assistant
cd "Agentic RAG System"
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
```

**Important:** Never upload your actual API key or `.env` file to GitHub.

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🧪 Example Use Cases

### 1. Knowledge-Based Question Answering

**Question:**

What are the main components of a Convolutional Neural Network (CNN), and what is the role of each component?

**Expected Workflow:**

Hybrid Search → Retrieval Evaluation → Summarization → Grounded Answer

### 2. Mathematical Calculation

**Question:**

Calculate the average of 85, 90, 75, and 95.

**Result:**

86.25

### 3. Data Analysis

The system supports statistical tasks such as:

- Mean
- Median
- Minimum
- Maximum

## 🚀 Future Improvements

- Improve source-level citations and document traceability.
- Expand the knowledge base with additional documents.
- Enhance retrieval and evaluation strategies.
- Improve agent reasoning and tool orchestration.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

**Tarek Sabry**

AI & Data Science Enthusiast

**GitHub:** [tarek-sabry](https://github.com/tarek-sabry)

**Project Repository:** [Agentic RAG – Intelligent Knowledge Assistant](https://github.com/tarek-sabry/Agentic-RAG-Intelligent-Knowledge-Assistant)

---

⭐ If you find this project interesting, feel free to explore the repository.
