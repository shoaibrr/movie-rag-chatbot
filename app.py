# app.py - SIMPLE VERSION
# Streamlit UI for Movie RAG Chatbot

import streamlit as st
from rag_bot import MovieRAGBot

# Page title
st.set_page_config(page_title="Movie Chatbot", page_icon="🎬")
st.title("🎬 Movie RAG Chatbot")

# Initialize the bot (only once)
@st.cache_resource
def load_bot():
    return MovieRAGBot()

bot = load_bot()

# Example questions
st.sidebar.markdown("### Try these questions:")
examples = [
    "Find action movies with rating above 8",
    "What movies did Christopher Nolan direct?",
    "Romantic comedies from 2016",
    "Movies with Leonardo DiCaprio"
]

for ex in examples:
    if st.sidebar.button(ex):
        st.session_state.question = ex

# Chat input
user_input = st.chat_input("Ask about movies...")

# Handle question from button
if 'question' in st.session_state:
    user_input = st.session_state.question
    del st.session_state.question

# Process and show answer
if user_input:
    # Show user question
    st.chat_message("user").write(user_input)
    
    # Get answer from bot
    with st.spinner("Thinking..."):
        result = bot.ask(user_input)
    
    # Show bot answer
    st.chat_message("assistant").write(result['answer'])
    
    # Show sources
    if result['sources']:
        with st.expander("📚 Sources"):
            for src in result['sources']:
                st.write(f"- {src}")