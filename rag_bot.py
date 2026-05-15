# rag_bot.py
# RAG (Retrieval-Augmented Generation) Logic for Movie Chatbot

import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from config import *

class MovieRAGBot:
    def __init__(self):
        """Initialize the RAG bot - loads models and prepares data"""
        print("🚀 Initializing Movie RAG Chatbot...")
        
        # 1. Initialize Groq client (for generating answers)
        print("📡 Connecting to Groq...")
        self.groq_client = Groq(api_key=GROQ_API_KEY)
        self.llm_model = LLM_MODEL
        
        # 2. Initialize embedding model (converts text to vectors)
        print("📚 Loading embedding model...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        
        # 3. Initialize vector database
        print("🗄️ Setting up vector database...")
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.create_collection("movies")
        
        # 4. Load and prepare movie data
        print("🎬 Loading movie data...")
        self.df = pd.read_csv(CSV_PATH)
        self._prepare_movies()
        
        print("✅ Chatbot ready! Ask me about movies!")
    
    def _prepare_movies(self):
        """Convert all movies to embeddings and store in vector database"""
        
        # Fill missing values (some movies have empty fields)
        self.df['Description'] = self.df['Description'].fillna("")
        self.df['Revenue (Millions)'] = self.df['Revenue (Millions)'].fillna(0)
        self.df['Metascore'] = self.df['Metascore'].fillna(0)
        
        # Create rich search text for each movie
        # This combines all movie info into one searchable string
        search_texts = []
        for _, row in self.df.iterrows():
            text = f"""
Title: {row['Title']}
Genre: {row['Genre']}
Description: {row['Description']}
Director: {row['Director']}
Actors: {row['Actors']}
Year: {row['Year']}
Rating: {row['Rating']}
Revenue: ${row['Revenue (Millions)']} million
Metascore: {row['Metascore']}
"""
            search_texts.append(text)
        
        # Generate embeddings for all movies (convert text to numbers)
        print(f"🔢 Generating embeddings for {len(search_texts)} movies...")
        print("   ⏳ This takes 30-60 seconds on first run...")
        embeddings = self.embedder.encode(search_texts)
        
        # Store everything in ChromaDB vector database
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=search_texts,
            metadatas=[
                {
                    "title": row['Title'],
                    "year": int(row['Year']),
                    "rating": row['Rating'],
                    "genre": row['Genre']
                }
                for _, row in self.df.iterrows()
            ],
            ids=[str(i) for i in range(len(self.df))]
        )
        
        print(f"✅ Stored {len(search_texts)} movies in vector database!")
    
    def search(self, query, k=TOP_K_RESULTS):
        """Search for movies relevant to the user's question"""
        
        # Convert question to embedding
        query_embedding = self.embedder.encode([query])
        
        # Search vector database for similar movies
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=k
        )
        
        return results
    
    def generate_answer(self, question, context):
        """Generate answer using Groq LLM based on retrieved context"""
        
        prompt = f"""You are a helpful movie recommendation assistant.

IMPORTANT RULES:
1. ONLY use information from the CONTEXT below
2. If the answer is NOT in the context, say "I don't have that information"
3. Be concise and helpful
4. Include movie titles when relevant

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""
        
        response = self.groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=self.llm_model,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )
        
        return response.choices[0].message.content
    
    def ask(self, question):
        """Main method to ask a question - this is what the UI will call"""
        
        print(f"\n❓ Question: {question}")
        
        # Step 1: Search for relevant movies
        search_results = self.search(question)
        
        # Step 2: Build context from search results
        context = "\n\n---\n\n".join(search_results['documents'][0])
        
        # Step 3: Generate answer using LLM
        answer = self.generate_answer(question, context)
        
        # Step 4: Extract sources (movie titles) for citations
        sources = []
        for doc in search_results['documents'][0][:3]:
            # Extract title from the document
            lines = doc.strip().split('\n')
            for line in lines:
                if line.startswith('Title:'):
                    sources.append(line.replace('Title:', '').strip())
                    break
        
        return {
            'question': question,
            'answer': answer,
            'sources': sources,
            'retrieved_count': len(search_results['documents'][0])
        }
    
    def get_movie_count(self):
        """Return number of movies in database"""
        return len(self.df)