#!/usr/bin/env python3
"""
Demo 4: Retrieval Augmented Generation (RAG)
=============================================
This demo shows how to build a RAG system that:
1. Loads and chunks a markdown document
2. Creates embeddings using OpenAI's embedding API
3. Performs hybrid search (semantic + BM25)
4. Uses retrieved context to answer questions

Usage:
    python demo4_rag.py           # Interactive mode selection
    python demo4_rag.py --demo    # Run automated demo
    python demo4_rag.py --interactive  # Ask your own questions
"""

import os
import sys
import re
import numpy as np
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

# Load environment variables from .env file
load_dotenv()


def create_client() -> OpenAI:
    """Create and return an OpenAI client configured from environment variables."""
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )


# ============================================================================
# DOCUMENT CHUNKING
# ============================================================================

@dataclass
class Chunk:
    """Represents a chunk of text from the document."""
    id: int
    text: str
    heading: Optional[str] = None
    embedding: Optional[list] = None


def chunk_markdown(content: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """
    Split markdown content into chunks, respecting heading boundaries.
    
    Args:
        content: The markdown content to chunk
        chunk_size: Target size for each chunk (in characters)
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of Chunk objects
    """
    chunks = []
    chunk_id = 0
    
    # Split by headings first
    sections = re.split(r'(^#{1,3}\s+.+$)', content, flags=re.MULTILINE)
    
    current_heading = None
    current_text = ""
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
            
        # Check if this is a heading
        if re.match(r'^#{1,3}\s+', section):
            # Save previous section if exists
            if current_text:
                # Split large sections into smaller chunks
                text_chunks = split_text(current_text, chunk_size, overlap)
                for text in text_chunks:
                    chunks.append(Chunk(
                        id=chunk_id,
                        text=text.strip(),
                        heading=current_heading
                    ))
                    chunk_id += 1
            
            current_heading = section.lstrip('#').strip()
            current_text = ""
        else:
            current_text += "\n" + section
    
    # Don't forget the last section
    if current_text:
        text_chunks = split_text(current_text, chunk_size, overlap)
        for text in text_chunks:
            chunks.append(Chunk(
                id=chunk_id,
                text=text.strip(),
                heading=current_heading
            ))
            chunk_id += 1
    
    return chunks


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into chunks of approximately chunk_size characters."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at sentence or paragraph boundary
        if end < len(text):
            # Look for paragraph break
            para_break = text.rfind('\n\n', start, end)
            if para_break > start + chunk_size // 2:
                end = para_break
            else:
                # Look for sentence break
                sentence_break = max(
                    text.rfind('. ', start, end),
                    text.rfind('? ', start, end),
                    text.rfind('! ', start, end),
                )
                if sentence_break > start + chunk_size // 2:
                    end = sentence_break + 1
        
        chunks.append(text[start:end])
        start = end - overlap if end < len(text) else end
    
    return chunks


# ============================================================================
# EMBEDDINGS
# ============================================================================

def create_embeddings(client: OpenAI, texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """
    Create embeddings for a list of texts using OpenAI's embedding API.
    
    Args:
        client: OpenAI client
        texts: List of texts to embed
        model: Embedding model to use
        
    Returns:
        List of embedding vectors
    """
    response = client.embeddings.create(
        model=model,
        input=texts,
    )
    
    return [item.embedding for item in response.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ============================================================================
# BM25 SEARCH
# ============================================================================

def tokenize(text: str) -> list[str]:
    """Simple tokenizer for BM25."""
    # Lowercase and split on non-alphanumeric
    tokens = re.findall(r'\w+', text.lower())
    return tokens


class BM25Index:
    """BM25 index for keyword-based search."""
    
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
    
    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """
        Search for chunks matching the query.
        
        Returns:
            List of (chunk, score) tuples sorted by score descending
        """
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include if there's a match
                results.append((self.chunks[idx], scores[idx]))
        
        return results


# ============================================================================
# HYBRID SEARCH (SEMANTIC + BM25)
# ============================================================================

class HybridRetriever:
    """
    Hybrid retriever combining semantic search (embeddings) with BM25.
    Uses reciprocal rank fusion to combine results.
    """
    
    def __init__(self, client: OpenAI, chunks: list[Chunk], embedding_model: str = "text-embedding-3-small"):
        self.client = client
        self.chunks = chunks
        self.embedding_model = embedding_model
        
        # Create BM25 index
        print("   Building BM25 index...")
        self.bm25_index = BM25Index(chunks)
        
        # Create embeddings for all chunks
        print("   Creating embeddings for chunks...")
        texts = [chunk.text for chunk in chunks]
        embeddings = create_embeddings(client, texts, embedding_model)
        
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding
        
        print(f"   Indexed {len(chunks)} chunks")
    
    def semantic_search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Search using embedding similarity."""
        query_embedding = create_embeddings(self.client, [query], self.embedding_model)[0]
        
        scores = []
        for chunk in self.chunks:
            similarity = cosine_similarity(query_embedding, chunk.embedding)
            scores.append((chunk, similarity))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def bm25_search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Search using BM25."""
        return self.bm25_index.search(query, top_k)
    
    def hybrid_search(self, query: str, top_k: int = 5, semantic_weight: float = 0.5) -> list[tuple[Chunk, float]]:
        """
        Hybrid search combining semantic and BM25 using reciprocal rank fusion.
        
        Args:
            query: Search query
            top_k: Number of results to return
            semantic_weight: Weight for semantic search (0-1), BM25 gets (1 - semantic_weight)
            
        Returns:
            List of (chunk, combined_score) tuples
        """
        k = 60  # RRF constant
        
        # Get results from both methods
        semantic_results = self.semantic_search(query, top_k=top_k * 2)
        bm25_results = self.bm25_search(query, top_k=top_k * 2)
        
        # Calculate RRF scores
        chunk_scores = {}
        
        # Semantic scores
        for rank, (chunk, _) in enumerate(semantic_results):
            rrf_score = semantic_weight * (1 / (k + rank + 1))
            chunk_scores[chunk.id] = chunk_scores.get(chunk.id, 0) + rrf_score
        
        # BM25 scores
        bm25_weight = 1 - semantic_weight
        for rank, (chunk, _) in enumerate(bm25_results):
            rrf_score = bm25_weight * (1 / (k + rank + 1))
            chunk_scores[chunk.id] = chunk_scores.get(chunk.id, 0) + rrf_score
        
        # Sort by combined score
        chunk_map = {chunk.id: chunk for chunk in self.chunks}
        results = [(chunk_map[cid], score) for cid, score in chunk_scores.items()]
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]


# ============================================================================
# RAG PIPELINE
# ============================================================================

class RAGPipeline:
    """Complete RAG pipeline for question answering."""
    
    def __init__(self, client: OpenAI, retriever: HybridRetriever):
        self.client = client
        self.retriever = retriever
        self.model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    
    def answer(self, question: str, top_k: int = 3, show_sources: bool = True) -> str:
        """
        Answer a question using retrieved context.
        
        Args:
            question: The user's question
            top_k: Number of chunks to retrieve
            show_sources: Whether to print retrieved sources
            
        Returns:
            The generated answer
        """
        # Retrieve relevant chunks
        results = self.retriever.hybrid_search(question, top_k=top_k)
        
        if show_sources:
            print(f"\n📚 Retrieved {len(results)} relevant chunks:")
            for i, (chunk, score) in enumerate(results, 1):
                heading = f"[{chunk.heading}]" if chunk.heading else ""
                preview = chunk.text[:100].replace('\n', ' ') + "..."
                print(f"   {i}. {heading} (score: {score:.4f})")
                print(f"      {preview}")
        
        # Build context from retrieved chunks
        context = "\n\n---\n\n".join([
            f"[Section: {chunk.heading or 'Unknown'}]\n{chunk.text}"
            for chunk, _ in results
        ])
        
        # Generate answer using LLM
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """You are a helpful assistant that answers questions based on the provided context.
                    
Rules:
- Only use information from the provided context
- If the context doesn't contain enough information, say so
- Be concise and accurate
- Quote relevant parts of the context when appropriate"""
                },
                {
                    "role": "user",
                    "content": f"""Context:
{context}

Question: {question}

Please answer the question based on the context above."""
                }
            ],
            temperature=0.3,
            max_tokens=500,
        )
        
        return response.choices[0].message.content


# ============================================================================
# SAMPLE DOCUMENT
# ============================================================================

SAMPLE_MARKDOWN = """
# Introduction to Machine Learning

Machine Learning (ML) is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves.

## Types of Machine Learning

### Supervised Learning

Supervised learning is the most common type of machine learning. In this approach, the algorithm learns from labeled training data, which includes both input features and the correct output. The goal is to learn a mapping function that can predict the output for new, unseen inputs.

Common supervised learning algorithms include:
- Linear Regression for predicting continuous values
- Logistic Regression for binary classification
- Decision Trees for both classification and regression
- Support Vector Machines (SVM) for classification
- Neural Networks for complex pattern recognition

### Unsupervised Learning

Unsupervised learning works with unlabeled data. The algorithm tries to find hidden patterns or structures in the input data without any guidance on what the output should be.

Key unsupervised learning techniques:
- Clustering (K-means, DBSCAN, Hierarchical)
- Dimensionality Reduction (PCA, t-SNE)
- Association Rule Learning (Apriori, FP-Growth)
- Anomaly Detection

### Reinforcement Learning

Reinforcement learning involves an agent learning to make decisions by interacting with an environment. The agent receives rewards or penalties based on its actions and learns to maximize cumulative reward over time.

Key concepts in reinforcement learning:
- Agent: The learner or decision maker
- Environment: The world the agent interacts with
- State: Current situation of the agent
- Action: Choices available to the agent
- Reward: Feedback from the environment
- Policy: Strategy the agent uses to determine actions

## Model Evaluation

### Training and Test Sets

To evaluate a model's performance, data is typically split into:
- Training set (70-80%): Used to train the model
- Validation set (10-15%): Used for hyperparameter tuning
- Test set (10-15%): Used for final evaluation

### Common Metrics

For classification problems:
- Accuracy: Percentage of correct predictions
- Precision: True positives / (True positives + False positives)
- Recall: True positives / (True positives + False negatives)
- F1 Score: Harmonic mean of precision and recall
- ROC-AUC: Area under the receiver operating characteristic curve

For regression problems:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (Coefficient of determination)

## Deep Learning

Deep learning is a subset of machine learning based on artificial neural networks with multiple layers (deep neural networks). It has achieved remarkable success in:

- Computer Vision: Image classification, object detection, facial recognition
- Natural Language Processing: Translation, sentiment analysis, text generation
- Speech Recognition: Voice assistants, transcription services
- Generative AI: Image generation, text generation, music composition

### Neural Network Architecture

A typical neural network consists of:
1. Input Layer: Receives the raw data
2. Hidden Layers: Process and transform the data
3. Output Layer: Produces the final prediction

Key components:
- Neurons: Basic computational units
- Weights: Parameters that are learned during training
- Activation Functions: Add non-linearity (ReLU, Sigmoid, Tanh)
- Loss Function: Measures prediction error
- Optimizer: Updates weights to minimize loss (SGD, Adam, RMSprop)

## Best Practices

### Data Preparation
- Handle missing values appropriately
- Normalize or standardize features
- Encode categorical variables
- Handle class imbalance

### Model Development
- Start with simple models before complex ones
- Use cross-validation for robust evaluation
- Monitor for overfitting and underfitting
- Document experiments and results

### Deployment Considerations
- Model versioning and tracking
- A/B testing in production
- Monitoring model performance over time
- Regular retraining with new data
"""


def run_demo(client: OpenAI, retriever: HybridRetriever, rag: RAGPipeline) -> None:
    """Run the automated demo."""
    print("\n" + "=" * 60)
    print("TESTING RAG PIPELINE")
    print("=" * 60)
    
    questions = [
        "What is supervised learning and what are some common algorithms?",
        "How do you evaluate a classification model?",
        "What is the difference between overfitting and underfitting?",
        "Explain the components of a neural network.",
        "What are the key concepts in reinforcement learning?",
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"QUESTION {i}: {question}")
        print("=" * 60)
        
        answer = rag.answer(question, top_k=3)
        print(f"\n💡 Answer:\n{answer}")
    
    # Demonstrate individual search methods
    print("\n" + "=" * 60)
    print("COMPARING SEARCH METHODS")
    print("=" * 60)
    
    test_query = "neural network layers"
    print(f"\nQuery: '{test_query}'")
    
    print("\n📊 Semantic Search Results:")
    semantic_results = retriever.semantic_search(test_query, top_k=3)
    for i, (chunk, score) in enumerate(semantic_results, 1):
        print(f"   {i}. [{chunk.heading}] (similarity: {score:.4f})")
    
    print("\n📊 BM25 Search Results:")
    bm25_results = retriever.bm25_search(test_query, top_k=3)
    for i, (chunk, score) in enumerate(bm25_results, 1):
        print(f"   {i}. [{chunk.heading}] (BM25 score: {score:.4f})")
    
    print("\n📊 Hybrid Search Results (combined):")
    hybrid_results = retriever.hybrid_search(test_query, top_k=3)
    for i, (chunk, score) in enumerate(hybrid_results, 1):
        print(f"   {i}. [{chunk.heading}] (RRF score: {score:.4f})")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


def interactive_mode(client: OpenAI, retriever: HybridRetriever, rag: RAGPipeline) -> None:
    """Interactive mode - ask your own questions."""
    print("\n" + "=" * 60)
    print("INTERACTIVE RAG MODE")
    print("=" * 60)
    print("\nAsk questions about the Machine Learning document.")
    print("The system will retrieve relevant chunks and generate answers.")
    print("\nTopics covered:")
    print("  • Types of ML (supervised, unsupervised, reinforcement)")
    print("  • Model evaluation metrics")
    print("  • Deep learning and neural networks")
    print("  • Best practices for ML projects")
    print("\nCommands:")
    print("  'quit' or 'exit' - End session")
    print("  'search <query>' - Show raw search results without answering")
    print("  'compare <query>' - Compare semantic vs BM25 vs hybrid search")
    print("-" * 60)
    
    while True:
        try:
            user_input = input("\n❓ Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit']:
            print("\nGoodbye!")
            break
        
        # Handle special commands
        if user_input.lower().startswith('search '):
            query = user_input[7:].strip()
            if query:
                print(f"\n🔍 Hybrid search results for: '{query}'")
                results = retriever.hybrid_search(query, top_k=5)
                for i, (chunk, score) in enumerate(results, 1):
                    print(f"\n   {i}. [{chunk.heading}] (score: {score:.4f})")
                    print(f"      {chunk.text[:200]}...")
            continue
        
        if user_input.lower().startswith('compare '):
            query = user_input[8:].strip()
            if query:
                print(f"\n📊 Comparing search methods for: '{query}'")
                
                print("\n   Semantic Search:")
                for i, (chunk, score) in enumerate(retriever.semantic_search(query, top_k=3), 1):
                    print(f"      {i}. [{chunk.heading}] (sim: {score:.4f})")
                
                print("\n   BM25 Search:")
                for i, (chunk, score) in enumerate(retriever.bm25_search(query, top_k=3), 1):
                    print(f"      {i}. [{chunk.heading}] (bm25: {score:.4f})")
                
                print("\n   Hybrid Search:")
                for i, (chunk, score) in enumerate(retriever.hybrid_search(query, top_k=3), 1):
                    print(f"      {i}. [{chunk.heading}] (rrf: {score:.4f})")
            continue
        
        # Regular question - use RAG pipeline
        try:
            answer = rag.answer(user_input, top_k=3)
            print(f"\n💡 Answer:\n{answer}")
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    print("=" * 60)
    print("DEMO 4: RETRIEVAL AUGMENTED GENERATION (RAG)")
    print("=" * 60)
    
    client = create_client()
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    print(f"\n📍 Using model: {model}")
    
    # Step 1: Chunk the document
    print("\n📄 Step 1: Chunking document...")
    chunks = chunk_markdown(SAMPLE_MARKDOWN, chunk_size=400, overlap=50)
    print(f"   Created {len(chunks)} chunks from the document")
    
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n   Chunk {i}: [{chunk.heading}]")
        print(f"   {chunk.text[:80]}...")
    print("   ...")
    
    # Step 2: Build the retriever (creates embeddings + BM25 index)
    print("\n🔍 Step 2: Building hybrid retriever...")
    retriever = HybridRetriever(client, chunks)
    
    # Step 3: Create RAG pipeline
    print("\n🤖 Step 3: Creating RAG pipeline...")
    rag = RAGPipeline(client, retriever)
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--demo':
            run_demo(client, retriever, rag)
            return
        elif sys.argv[1] == '--interactive':
            interactive_mode(client, retriever, rag)
            return
    
    # Interactive mode selection
    print("\n" + "-" * 40)
    print("Select mode:")
    print("  [1] Demo mode - Run automated examples")
    print("  [2] Interactive mode - Ask your own questions")
    print("-" * 40)
    
    try:
        choice = input("\nEnter choice (1 or 2): ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n\nGoodbye!")
        return
    
    if choice == '1':
        run_demo(client, retriever, rag)
    elif choice == '2':
        interactive_mode(client, retriever, rag)
    else:
        print("Invalid choice. Running demo mode by default.")
        run_demo(client, retriever, rag)


if __name__ == "__main__":
    main()
