📘 AI-Powered PDF Question Answering System

An intelligent system that lets you upload PDFs and ask questions, with answers retrieved using RAG (Retrieval-Augmented Generation) and semantic search.

🚀 Features

📂 Upload and process PDF documents

🔍 Extracts text and creates embeddings for semantic search

🤖 Ask natural language questions about your PDF

⚡ Fast and accurate answers powered by vector database (FAISS/Chroma)

🖥️ Simple and user-friendly interface (CLI or API)

🛠️ Tech Stack

Python 3.9+

FastAPI / Flask (backend)

LangChain (document processing & embeddings)

OpenAI / HuggingFace models (LLM for Q&A)

FAISS / Chroma (vector database)

PyPDF2 / pdfplumber (PDF text extraction)

📂 Project Structure
AI-PDF-QA/
 ┣ backend/
 ┃ ┣ app.py          # Main API server
 ┃ ┣ utils.py        # Helper functions
 ┣ data/
 ┃ ┣ sample.pdf      # Example document
 ┣ requirements.txt  # Dependencies
 ┣ README.md         # Project documentation
 ┣ .gitignore        # Ignore unnecessary files

⚙️ Installation & Setup
1. Clone the Repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

2. Create Virtual Environment (Optional but recommended)
python -m venv venv
source venv/bin/activate   # On Mac/Linux
venv\Scripts\activate      # On Windows

3. Install Requirements
pip install -r requirements.txt

4. Run the App
python backend/app.py

🧪 Usage

Place your PDF inside the data/ folder.

Start the backend (app.py).

Upload the PDF or load it automatically.

Ask questions like:

"What is the summary of this document?"

"List the key findings in section 2."

"Who are the authors of this paper?"

📌 Example

Input PDF: sample.pdf
Question: “What is the conclusion of this paper?”
Answer: “The study concludes that AI-powered tools improve productivity by 35%…”

📝 Requirements File Example

Your requirements.txt should include at least:

fastapi
uvicorn
langchain
openai
faiss-cpu
tiktoken
PyPDF2
python-dotenv

🚧 Limitations

Works best with English PDFs

Large PDFs may take longer to process

Requires API key for LLM access (e.g., OpenAI)

🤝 Contribution

Pull requests are welcome. For major changes, please open an issue first to discuss what you’d like to change.
