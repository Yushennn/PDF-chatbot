# Local PDF Chatbot powered by Qwen2.5-3B

This is a local PDF chatbot powered by a Large Language Model. To ensure dependency stability and prevent version conflicts, this project separates the backend model deployment from the frontend application using two independent virtual environments.

## Architecture

This project consists of two main components:
1. **Model Server**: Deploys the `Qwen2.5-3B-Instruct-AWQ` model using `vLLM` to provide a high-performance inference API.
2. **PDF Chatbot App**: An interactive frontend built with `Streamlit` that handles PDF parsing and dialogue logic.

## Prerequisites

- Python 3.9+ (Recommended)
- CUDA-enabled NVIDIA GPU (Required for vLLM acceleration)

## Setup

To avoid package version conflicts, please create two separate virtual environments.

### 1. Model Environment

First, create and activate the environment for running vLLM:

```bash
# Create a virtual environment
python3 -m venv venv_model

# Activate the virtual environment (Windows: venv_model\Scripts\activate)
source venv_model/bin/activate

# Install required packages for the vLLM
pip install -r requirements_llm.txt

# Download the Qwen2.5-3B-Instruct-AWQ model 
huggingface-cli download Qwen/Qwen2.5-3B-Instruct-AWQ
```

### 2. App Environment
Next, open a new terminal, then create and activate the environment for the frontend app:
```bash
# Create a virtual environment
python3 -m venv venv_app

# Activate the virtual environment (Windows: venv_app\Scripts\activate)
source venv_app/bin/activate

# Install required packages for the app
pip install -r requirements_app.txt
```

## Usage
To run this project completely, you need to open two separate terminal windows to start the model server and the frontend interface.

### Terminal 1. Start the LLM Server
In the `venv_model` environment, start the vLLM server. The following command is specifically optimized for consumer-grade GPUs with 8GB VRAM:
```bash
source venv_model/bin/activate

vllm serve Qwen/Qwen2.5-3B-Instruct-AWQ \
  --quantization awq \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --enable-prefix-caching
```
#### Parameter Explanations:
 - `--quantization awq`: Utilizes AWQ 4-bit quantization to significantly reduce the model's memory consumption.
 - `--gpu-memory-utilization 0.85`: Restricts vLLM to use only 85% of the available GPU memory. This prevents Out-Of-Memory (OOM).
 - `--max-model-len 8192`: Caps the context window at 8K tokens. Since KV cache memory scales with sequence length, this strict limit effectively controls dynamic VRAM expansion during long PDF conversations.
 - `--enable-prefix-caching`: Enables KV cache reuse for shared context (e.g., system prompts or the uploaded PDF text).

### Terminal 2. Start the Streamlit App
In the `venv_app` environment, start the frontend application:
```bash
source venv_app/bin/activate

streamlit run chatpdf.py
```
After execution, open http://localhost:8501 by your browser, where you can upload PDFs and start chatting with the bot.
Use `ctrl + C` to end both terminal.

### Stopping the Services

To shut down both the vLLM server and the Streamlit application, press `Ctrl + C` in their respective terminal windows.

## Acknowledgments

* The initial concept and partial architecture of this project were inspired by [PDF-chatbot](https://github.com/c-viswanath/PDF-Chatbot).