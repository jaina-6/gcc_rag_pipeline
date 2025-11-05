# GCC Legal RAG Chatbot

This project uses a Retrieval-Augmented Generation (RAG) pipeline built with:
- **LangChain**
- **FAISS**
- **Ollama** (local embedding & LLM)

### Features
- Query GCC (Gulf Cooperation Council) legal documents.
- Uses `nomic-embed-text` embeddings.
- Flask-based interactive chatbot UI.

###  Setup
Step 1. Clone the Repository
Download or clone this repository to your local system.

Step 2. Create a Virtual Environment
Create a Python virtual environment to manage dependencies.

Step 3. Install Required Dependencies
Install all necessary Python libraries listed in the requirements.txt file.

Step 4. Install Ollama
Download Ollama from its official website: https://ollama.ai/download
Verify that it is installed correctly by checking its version.

Step 5. Prepare the GCC Legal Dataset
Ensure you have a dataset file named gcc.csv in the project directory.
The dataset should include:
Country
Legal Document Title
Document Type
Publication Year
Legal Document Link
Summary

Step 6. Run the Application
Start the Flask web server using the main Python file.
Once the server starts, open your browser and go to http://127.0.0.1:5000
.
### Example Questions
- “What are the cybercrime laws in the UAE?”
- “List major labor laws in Saudi Arabia.”

