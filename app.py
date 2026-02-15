import streamlit as st
import os
from dotenv import load_dotenv

from rag.loader import load_pdfs
from rag.splitter import split_documents
from rag.vector_store import create_vector_store, load_vector_store
from rag.retriever import retrieve_docs
from rag.llm import get_llm

load_dotenv()

st.set_page_config(page_title="E-commerce Knowledge Bot", layout="wide")

st.title("🛒 E-commerce Knowledge Bot")

# Upload Section
uploaded_files = st.sidebar.file_uploader(
    "Upload Product Manuals / FAQs",
    type="pdf",
    accept_multiple_files=True
)

if st.sidebar.button("Process Documents"):
    with st.spinner("Processing..."):
        docs = load_pdfs(uploaded_files)
        chunks = split_documents(docs)
        vectorstore = create_vector_store(chunks)
        st.success("Documents Processed & Indexed!")

# Load Vector Store
vectorstore = None

if os.path.exists("vector_db/index.faiss"):
    vectorstore = load_vector_store()

    user_question = st.text_input("Ask about your product:")

    
    if user_question and vectorstore:
        with st.spinner("Thinking..."):
            docs = retrieve_docs(vectorstore, user_question)

            context = "\n\n".join([doc.page_content for doc in docs])

            prompt = f"""
You are a helpful E-commerce Product Assistant.
Answer the question using ONLY the context below.

Context:
{context}

Question:
{user_question}

If answer is not found, say:
"I cannot find this information in the uploaded documents."
"""

            llm = get_llm()
            response = llm.invoke(prompt)
            response = response.content
            st.subheader("Answer:")
            st.write(response)

            st.subheader("Sources:")
            for doc in docs:
                st.write(f"📄 {doc.metadata['source']}")
                st.caption(doc.page_content[:300])
