import os
import time
import re
import shutil
import streamlit as st

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

#vLLM settings
llm = ChatOpenAI(
    model="Qwen/Qwen2.5-3B-Instruct-AWQ",
    openai_api_base="http://localhost:8000/v1",
    openai_api_key="local-vllm",
    temperature=0,
    streaming=True 
)

#prompt template(make sure KV cache could hit)
RAG_PROMPT_TEMPLATE = """你是一個專業的分析助理。請根據下方的【參考內容】精確回答問題。
所有內容都使用繁體中文來回答。

【參考內容】：
{context}

使用者問題：{question}
回答："""
prompt_template = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

# if the PDF content is too large, we will use RAG to avoid OOM
SAFE_CHAR_LIMIT = 5500

@st.cache_resource(show_spinner=False)
def process_pdf(directory, _file_hash=""):
    file_loader = PyPDFDirectoryLoader(directory)
    docs = file_loader.load()
    # clean PDF text
    for doc in docs:
        doc.page_content = clean_pdf_text(doc.page_content)
    # concatenate all text to measure total characters
    full_text = "\n\n".join([doc.page_content for doc in docs])
    total_chars = len(full_text)
    
    # decide to use Full Context or RAG based on total characters
    if total_chars <= SAFE_CHAR_LIMIT:
        # use Full Context
        return "Full Context", full_text, None, total_chars
    else:
        # use RAG
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        return "RAG", None, vectorstore.as_retriever(), total_chars


def clean_pdf_text(text):    # solve the problem of broken sentences due to PDF parsing
    # use regular expressions to find single \n that are not preceded or followed by another \n
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    
    # 2. Normalize multiple consecutive newlines to double newlines (preserve actual paragraph breaks)
    text = re.sub(r'\n{2,}', '\n\n', text)
    
    return text.strip()

# UI configuration
st.set_page_config(page_title="PDF chatbot", layout="wide", page_icon="🧪")
st.title("🧪 PDF Chatbot")

st.sidebar.title("Parameters")

# empty state for documents
if st.sidebar.button("🗑️ Clear Documents and Cache"):
    if os.path.exists("documents/"):
        shutil.rmtree("documents/")
    if os.path.exists("./chroma_db"): # Preventively delete old physical DB
        shutil.rmtree("./chroma_db")
    st.cache_resource.clear()
    st.rerun()

# upload PDF files
save_directory = "documents/"
if not os.path.exists(save_directory):
    os.makedirs(save_directory)

uploaded_files = st.sidebar.file_uploader("Upload PDF", accept_multiple_files=True, type="pdf")

if uploaded_files:
    files_changed = False
    for uploaded_file in uploaded_files:
        save_path = os.path.join(save_directory, uploaded_file.name)
        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            files_changed = True
    
    if files_changed:
        st.sidebar.success("✅ Files have been written to disk, preparing to build index...")

# main function
# check the file is existing
existing_files = os.listdir(save_directory) if os.path.exists(save_directory) else []

if len(existing_files) > 0:
    # Hash the file list to detect changes
    current_hash = f"{len(existing_files)}" 
    
    with st.status("🛠️ System analyzing documents...", expanded=False) as status:
        # get mode_key, full_text, retriever, total_chars
        mode_key, full_text, retriever, total_chars = process_pdf(save_directory, _file_hash=current_hash)
        
        # update status bar with system's "intelligent decision"
        status.update(label=f"✅ Environment Ready | System Auto-Selected: {mode_key} (Total Characters: {total_chars})", state="complete")

    # chat input
    if user_input := st.chat_input("Please enter your question..."):
        
        # prepare Context(refernece PDF content)
        if mode_key == "Full Context":
            context = full_text
        else:
            search_docs = retriever.invoke(user_input)
            context = "\n\n".join([d.page_content for d in search_docs])
        
        # assemble the final prompt string
        final_prompt = prompt_template.format(context=context, question=user_input)
        
        # print the prompt in terminal for debugging and verification 
        print("\n" + "="*30 + f" [實驗 Prompt - {mode_key}] " + "="*30)
        print(final_prompt[:300] + "\n... (省略後續內容) ...")
        print("="*80 + "\n")

        # show user input in the chat interface
        st.chat_message("user").write(user_input)
        
        # start inference and measure TTFT and total time
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            # count TTFT using time.perf_counter() 
            start_time = time.perf_counter()
            ttft = None
            
            for chunk in llm.stream(final_prompt):
                if ttft is None and chunk.content: 
                    ttft = time.perf_counter() - start_time
                
                full_response += chunk.content
                response_placeholder.markdown(full_response + "▌")
            
            # inference complete, calculate total time
            total_time = time.perf_counter() - start_time
            
            # output the TTFT and total time in the chat interface
            metrics_line = f"\n\n[TTFT: {ttft:.4f}s | Total: {total_time:.4f}s]"
            full_response += metrics_line
            
            response_placeholder.markdown(full_response)
else:
    st.info("💡 Please upload a PDF on the left to start the chatbot.")