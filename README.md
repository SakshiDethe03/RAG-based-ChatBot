# 📄 RAG-based Chatbot

An AI-powered document chatbot that allows users to interact with their documents and get answers to their questions.

Instead of manually searching through lengthy documents, simply upload a PDF or provide a document URL and ask questions in natural language. The chatbot retrieves relevant information and generates answers based on the provided content.

## 🚀 Live Demo

🔗 **Live Application:** [RAG-Based-ChatBot](https://rag-based-chatbot-01.streamlit.app/)

## ✨ Features

- **PDF Upload:** Upload your own PDF documents.
- **Document URL:** Load documents directly using a URL.
- **Ask Questions:** Chat with your documents using natural language.
- **Context-Based Answers:** Get answers based on the information available in your document.
- **Source Context:** View the retrieved document content used to generate answers.
- **Adjustable Retrieval:** Control how much document context is considered while answering.

## 📸 Screenshots

### 1. Application Interface
![Application Interface](assets/01-app-interface.png)

### 2. Document Processing
![Document Processing](assets/02-document-processing.png)

### 3. Completion of Document Processing 
![Document Processing Completed](assets/03-document-processing-complete.png)

### 4. Chat with Your Document
![Chat Interface](assets/04-document-based-questioning.png)

### 5. Retrieved Context
![Retrieved Context](assets/05-contexts.png)

### 6. RAG-Based ChatBot
![RAG-based ChatBot](assets/06-rag-based-chatbot.png)


## 🛠️ Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/SakshiDethe03/RAG-based-ChatBot.git
```

### 2. Navigate to the Project Folder

```bash
cd RAG-based-ChatBot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Mac/Linux**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install streamlit python-dotenv langchain langchain-openrouter langchain-core langchain-docling langchain-huggingface langchain-text-splitters sentence-transformers tiktoken
```

### 5. Configure API Key

Create a `.env` file in the project root directory and add:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
LLM_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
```

Get your API key from [OpenRouter](https://openrouter.ai/).

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💻 Tech Stack

- **Python** – Core programming language
- **Streamlit** – User interface
- **LangChain** – Document and AI workflow integration
- **Docling** – Document processing
- **Hugging Face** – Text embeddings
- **OpenRouter** – AI model access

## 👩‍💻 Author

**Sakshi Dethe**

GitHub: [@SakshiDethe03](https://github.com/SakshiDethe03)

---

⭐ If you find this project interesting, feel free to explore the repository!