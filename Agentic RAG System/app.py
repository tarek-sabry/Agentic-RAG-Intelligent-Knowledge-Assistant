
# Step: Complete Agentic RAG Streamlit Application

import os
import re
import json
import ast
import operator
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# Configure Streamlit
st.set_page_config(
    page_title="Agentic RAG System",
    page_icon="🤖",
    layout="wide"
)

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Check your .env file.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

MODEL_NAME = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

BASE_DIR = Path(__file__).parent
TOP_K = 15
MAX_CONTEXT_CHARS = 18000


# Load Knowledge Base
@st.cache_data
def load_data():

    chunks_path = BASE_DIR / "chunks.csv"
    embeddings_path = BASE_DIR / "embeddings.npy"
    config_path = BASE_DIR / "config.json"

    for file_path in [chunks_path, embeddings_path, config_path]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path.name}"
            )

    chunks = pd.read_csv(chunks_path)
    vectors = np.load(embeddings_path)

    with open(config_path, "r") as file:
        config = json.load(file)

    if not {"source", "text"}.issubset(chunks.columns):
        raise ValueError(
            "chunks.csv must contain source and text columns."
        )

    if len(chunks) != len(vectors):
        raise ValueError(
            "The number of chunks does not match the embeddings."
        )

    return chunks, vectors, config


# Load Embedding Model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


# Initialize BM25
@st.cache_resource
def initialize_bm25(texts):

    tokenized_corpus = [
        str(text).lower().split()
        for text in texts
    ]

    return BM25Okapi(tokenized_corpus)


# Initialize Components
try:

    chunks_df, embeddings, config = load_data()

    embedding_model = load_embedding_model()

    bm25 = initialize_bm25(
        tuple(chunks_df["text"].fillna("").astype(str))
    )

except Exception as error:

    st.error(f"Initialization error: {error}")
    st.stop()


# LLM Helper
def ask_llm(prompt, temperature=0.2):

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature
    )

    return response.choices[0].message.content.strip()


# Dense Retrieval
def dense_search(query, top_k=TOP_K):

    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = np.dot(embeddings, query_embedding)

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in indices:

        results.append({
            "source": chunks_df.iloc[index]["source"],
            "text": chunks_df.iloc[index]["text"],
            "score": float(scores[index])
        })

    return results


# Keyword Retrieval
def keyword_search(query, top_k=TOP_K):

    scores = bm25.get_scores(
        query.lower().split()
    )

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in indices:

        results.append({
            "source": chunks_df.iloc[index]["source"],
            "text": chunks_df.iloc[index]["text"],
            "score": float(scores[index])
        })

    return results


# Hybrid Retrieval
def hybrid_search(query, top_k=TOP_K):

    dense_results = dense_search(query, top_k)
    keyword_results = keyword_search(query, top_k)

    rrf_scores = {}
    text_to_item = {}

    for item in dense_results + keyword_results:
        text_to_item[item["text"]] = item

    for rank, item in enumerate(dense_results):

        key = item["text"]

        rrf_scores[key] = (
            rrf_scores.get(key, 0)
            + 1 / (60 + rank + 1)
        )

    for rank, item in enumerate(keyword_results):

        key = item["text"]

        rrf_scores[key] = (
            rrf_scores.get(key, 0)
            + 1 / (60 + rank + 1)
        )

    sorted_texts = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:top_k]

    return [
        text_to_item[text]
        for text in sorted_texts
    ]


# Agent Planner
def agent_planner(question):

    prompt = f"""
You are an intelligent Agentic RAG planner.

Analyze the user's question and select the necessary tools.

Available tools:
- dense_search
- keyword_search
- hybrid_search
- summarization
- calculation
- data_analysis

Planning rules:

1. Conceptual knowledge questions:
   Select hybrid_search and summarization.

2. Mathematical questions:
   Select calculation only.

3. Questions about knowledge base statistics:
   Select data_analysis only.

4. Complex knowledge questions:
   Select hybrid_search and summarization.

5. Questions outside the knowledge base:
   Select hybrid_search and summarization to verify
   whether supporting information exists.

6. Never use external web search.

7. Select only the necessary tools.

Return valid JSON only, using this structure:

{{
    "task": "short task description",
    "steps": [
        "first step",
        "second step"
    ],
    "tools": [
        "hybrid_search",
        "summarization"
    ],
    "retrieval_strategy": "hybrid or none"
}}

User question:
{question}
"""

    try:

        result = ask_llm(prompt, temperature=0)

        start = result.find("{")
        end = result.rfind("}") + 1

        plan = json.loads(result[start:end])

        allowed_tools = {
            "dense_search",
            "keyword_search",
            "hybrid_search",
            "summarization",
            "calculation",
            "data_analysis"
        }

        selected_tools = [
            tool
            for tool in plan.get("tools", [])
            if tool in allowed_tools
        ]

        if not selected_tools:
            raise ValueError("No valid tools selected.")

        if "calculation" in selected_tools:
            selected_tools = ["calculation"]

        elif "data_analysis" in selected_tools:
            selected_tools = ["data_analysis"]

        else:
            selected_tools = [
                "hybrid_search",
                "summarization"
            ]

        plan["tools"] = selected_tools

        return plan

    except Exception:

        return {
            "task": "Answer the user's question",
            "steps": [
                "Retrieve relevant knowledge",
                "Generate a source-based answer"
            ],
            "tools": [
                "hybrid_search",
                "summarization"
            ],
            "retrieval_strategy": "hybrid"
        }


# Retrieval Evaluation
def evaluate_chunk(question, chunk):

    prompt = f"""
Evaluate how useful this document is for answering the question.

Choose exactly one category:

Relevant
Partially Relevant
Irrelevant

Definitions:

Relevant:
The document directly contains information that answers
a specific part of the question.

Partially Relevant:
The document contains useful technical information related
to the question, but does not fully answer it by itself.

Irrelevant:
The document has no meaningful information that helps
answer the question.

Important:
Do not classify a document as Partially Relevant merely
because it does not answer the entire question.
If it contains a useful component, definition, explanation,
or technical detail requested by the question, it is relevant
or partially relevant.

Question:
{question}

Document:
{chunk}

Return only one category.
"""

    try:

        result = ask_llm(
            prompt,
            temperature=0
        ).strip().lower()

        if "partially relevant" in result:
            return "Partially Relevant"

        if re.search(r"\brelevant\b", result):
            return "Relevant"

        return "Irrelevant"

    except Exception:

        return "Irrelevant"


# Query Refinement
def refine_query(question, previous_results):

    context = "\n\n".join(
        item["text"][:500]
        for item in previous_results[:5]
    )

    prompt = f"""
Improve the search query to find more relevant
information in a technical knowledge base.

Original question:
{question}

Previously retrieved information:
{context}

Return only the improved search query.
"""

    return ask_llm(
        prompt,
        temperature=0
    )


# Agentic Retrieval
def agentic_retrieval(question, top_k=TOP_K):

    current_query = question

    history = []

    for attempt in range(2):

        results = hybrid_search(
            current_query,
            top_k=top_k
        )

        evaluations = []

        for item in results:

            evaluation = evaluate_chunk(
                question,
                item["text"]
            )

            evaluations.append(evaluation)

        relevant_results = [
            item
            for item, label in zip(results, evaluations)
            if label == "Relevant"
        ]

        partial_results = [
            item
            for item, label in zip(results, evaluations)
            if label == "Partially Relevant"
        ]

        irrelevant_count = evaluations.count("Irrelevant")

        relevant_count = len(relevant_results)
        partial_count = len(partial_results)

        history.append({
            "attempt": attempt + 1,
            "query": current_query,
            "relevant": relevant_count,
            "partially_relevant": partial_count,
            "irrelevant": irrelevant_count
        })

        # Accept sufficient relevant evidence
        enough_relevant = relevant_count >= 2

        # Accept multiple partially relevant documents
        # only when they outnumber irrelevant documents
        enough_partial = (
            partial_count >= 5
            and partial_count > irrelevant_count
        )

        if enough_relevant or enough_partial:

            verified_results = (
                relevant_results + partial_results
            )

            return (
                verified_results,
                history,
                True
            )

        if attempt == 0:

            try:

                current_query = refine_query(
                    question,
                    results
                )

            except Exception:

                current_query = question

    return [], history, False


# Safe Calculation Tool
def calculation_tool(expression):

    if len(expression) > 200:
        raise ValueError("Expression is too long.")

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg
    }

    def evaluate(node):

        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float)
        ):
            return node.value

        if (
            isinstance(node, ast.BinOp)
            and type(node.op) in allowed_operators
        ):

            if isinstance(node.op, ast.Pow):

                exponent = evaluate(node.right)

                if abs(exponent) > 10:
                    raise ValueError("Exponent is too large.")

                return evaluate(node.left) ** exponent

            return allowed_operators[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if (
            isinstance(node, ast.UnaryOp)
            and type(node.op) in allowed_operators
        ):

            return allowed_operators[type(node.op)](
                evaluate(node.operand)
            )

        raise ValueError(
            "Unsupported mathematical expression."
        )

    tree = ast.parse(
        expression,
        mode="eval"
    )

    return evaluate(tree.body)


# Extract Calculation Expression
# Extract and clean calculation expressions
def extract_calculation_expression(question):
    prompt = f"""
    Extract the mathematical expression needed to answer this question.

    Return ONLY a valid Python mathematical expression.
    Do not use markdown, code fences, explanations, or backslashes.

    Question: {question}
    """

    response = ask_llm(prompt)

    if not response:
        return None

    expression = response.strip()

    expression = re.sub(r"```(?:python)?", "", expression)
    expression = expression.replace("```", "")
    expression = expression.replace("\\", "")
    expression = expression.strip()

    expression = re.sub(r"^expression\s*:\s*", "", expression, flags=re.IGNORECASE)
    expression = expression.strip()

    return expression if expression else None


# Data Analysis Tool
def data_analysis_tool():

    return {
        "total_chunks": int(len(chunks_df)),

        "sources": {
            str(key): int(value)
            for key, value in
            chunks_df["source"].value_counts().items()
        },

        "average_chunk_length": float(
            chunks_df["text"].str.len().mean()
        ),

        "total_characters": int(
            chunks_df["text"].str.len().sum()
        )
    }


# Generate Final Answer
def generate_final_answer(question, retrieved_documents):

    context_parts = []
    used_sources = []
    total_chars = 0

    for index, item in enumerate(
        retrieved_documents,
        start=1
    ):

        document_text = (
            f"Document {index}\n"
            f"Source: {item['source']}\n"
            f"Content:\n{item['text']}\n"
        )

        if total_chars + len(document_text) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(document_text)

        total_chars += len(document_text)

        if item["source"] not in used_sources:
            used_sources.append(item["source"])

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an expert technical assistant in an Agentic RAG system.

Answer the user's question using ONLY the retrieved context below.

Important instructions:

1. Identify every distinct point requested by the question.

2. Cover all relevant components and concepts explicitly
   supported by the retrieved documents.

3. Explain the role or function of each component separately
   whenever the context supports it.

4. Use headings or a table when the question asks for
   multiple components.

5. Do not confuse architectural components with
   training methods or general properties.

6. Do not invent information or use outside knowledge.

7. If the context supports only part of the question,
   answer that part and clearly identify what is missing.

8. Do not claim that the answer is comprehensive if
   the available sources are incomplete.

9. Mention the source filename alongside the supported
   information.

10. Partially relevant documents may contain useful facts.
    Use only the specific facts that are actually present
    in their text. Do not assume missing details.

11. Do not refuse to answer merely because each individual
    document covers only part of the question.

User Question:
{question}

Retrieved Context:
{context}

Write a clear, structured, source-based answer.
"""

    answer = ask_llm(
        prompt,
        temperature=0.2
    )

    return answer, used_sources


# Dynamic Tool Executor
def dynamic_tool_executor(question):

    plan = agent_planner(question)

    execution = {
        "status": "COMPLETED",
        "answer": None,
        "sources": [],
        "history": [],
        "plan": plan
    }

    for tool_name in plan["tools"]:

        if tool_name == "hybrid_search":

            results, history, sufficient = agentic_retrieval(
                question,
                top_k=TOP_K
            )

            execution["history"] = history

            if not sufficient:

                execution["status"] = "INSUFFICIENT"

                execution["answer"] = (
                    "The knowledge base does not contain enough "
                    "verified information to answer confidently."
                )

                return execution

            execution["retrieved_documents"] = results

        elif tool_name == "summarization":

            retrieved = execution.get(
                "retrieved_documents",
                []
            )

            if not retrieved:

                execution["status"] = "INSUFFICIENT"

                execution["answer"] = (
                    "No retrieved documents are available."
                )

                return execution

            answer, sources = generate_final_answer(
                question,
                retrieved
            )

            execution["answer"] = answer
            execution["sources"] = sources
            execution["status"] = "SUFFICIENT"

        elif tool_name == "calculation":

            expression = extract_calculation_expression(
                question
            )

            result = calculation_tool(expression)

            execution["expression"] = expression
            execution["answer"] = str(result)
            execution["status"] = "COMPLETED"

        elif tool_name == "data_analysis":

            stats = data_analysis_tool()

            prompt = f"""
Answer the user's question using only these statistics.

Knowledge Base Statistics:
{json.dumps(stats, indent=2)}

Question:
{question}

Give a concise and accurate answer.
"""

            execution["answer"] = ask_llm(prompt)
            execution["data_analysis"] = stats
            execution["status"] = "COMPLETED"

    return execution


# Streamlit Interface
st.title("🤖 Agentic RAG System")

st.caption(
    "An intelligent agent that plans, retrieves, evaluates, "
    "and generates source-based answers."
)


# Sidebar
st.sidebar.header("Knowledge Base")

st.sidebar.metric(
    "Total Chunks",
    len(chunks_df)
)

st.sidebar.metric(
    "Embedding Dimensions",
    embeddings.shape[1]
)

st.sidebar.write("Available Documents:")

for source in chunks_df["source"].unique():
    st.sidebar.write(f"- {source}")

st.sidebar.divider()

st.sidebar.caption(
    f"Embedding Model: {EMBEDDING_MODEL}"
)

st.sidebar.caption(
    f"LLM: {MODEL_NAME}"
)


# User Input
question = st.text_area(
    "Enter your question:",
    placeholder=(
        "What are the main components of a "
        "Convolutional Neural Network?"
    ),
    height=100
)


if st.button(
    "Ask Agent",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner(
            "Agent is planning, retrieving, and evaluating..."
        ):

            try:

                result = dynamic_tool_executor(
                    question.strip()
                )

                # Display Agent Plan
                st.subheader("Agent Plan")
                st.json(result["plan"])

                # Display Execution Status
                st.subheader("Execution Status")

                if result["status"] == "SUFFICIENT":

                    st.success(
                        "Sufficient retrieved information found."
                    )

                elif result["status"] == "INSUFFICIENT":

                    st.warning(
                        "Insufficient retrieved information."
                    )

                else:

                    st.info("Execution completed.")

                # Display Answer
                st.subheader("Answer")

                st.markdown(
                    result["answer"]
                    if result["answer"]
                    else "No answer generated."
                )

                # Display Sources
                if result["sources"]:

                    st.subheader("Sources")

                    for source in result["sources"]:
                        st.write(f"- {source}")

                # Display Retrieval History
                if result["history"]:

                    st.subheader("Retrieval History")

                    history_df = pd.DataFrame(
                        result["history"]
                    )

                    st.dataframe(
                        history_df,
                        use_container_width=True,
                        hide_index=True
                    )

                # Display Calculation
                if result.get("expression"):

                    st.subheader("Calculation")

                    st.code(
                        result["expression"]
                    )

                # Display Data Analysis
                if result.get("data_analysis"):

                    st.subheader(
                        "Knowledge Base Statistics"
                    )

                    st.json(
                        result["data_analysis"]
                    )

            except Exception as error:

                st.error(
                    f"An error occurred: {error}"
                )
