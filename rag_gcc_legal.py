import pandas as pd
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOllama


try:
    df = pd.read_csv("gcc.csv", quotechar='"', on_bad_lines='skip')
    print("✅ GCC dataset loaded successfully.")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()


df["content"] = (
    "Country: " + df["Country"].astype(str) + "\n"
    + "Title: " + df["Legal_Document_Title"].astype(str) + "\n"
    + "Type: " + df["Document_Type"].astype(str) + "\n"
    + "Year: " + df["Publication_Year"].astype(str) + "\n"
    + "Summary: " + df["Summary"].astype(str) + "\n"
    + "Link: " + df["Legal_Document_Link"].astype(str)
)

texts = df["content"].tolist()
print(f"📄 Loaded {len(texts)} legal documents from dataset.")


print("🔍 Generating embeddings using Ollama model...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")


print("💾 Creating FAISS vector database...")
vectorstore = FAISS.from_texts(texts, embeddings)
vectorstore.save_local("gcc_legal_faiss")
print("✅ FAISS vector store created and saved locally.")

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("🔎 Retriever ready (fetches top 3 relevant laws).")


print("🤖 Loading Ollama LLM...")
llm = ChatOllama(model="llama3") 


qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)
print("✅ RAG pipeline initialized successfully.")


query = "What are the cybercrime laws in the UAE?"
response = qa_chain.run(query)
print("\n🧾 Example Answer:")
print(response)


print("\n💬 You can now chat with the GCC Legal Dataset!")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("Ask about GCC laws: ")
    if user_input.lower() == "exit":
        print("👋 Exiting RAG pipeline.")
        break
    try:
        answer = qa_chain.run(user_input)
        print("🧠", answer)
    except Exception as e:
        print("⚠️ Error:", e)
