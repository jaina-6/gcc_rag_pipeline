from flask import Flask, render_template, request, jsonify
import pandas as pd
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOllama

app = Flask(__name__)

df = pd.read_csv("gcc.csv", quotechar='"', on_bad_lines='skip')

df["content"] = (
    "Country: " + df["Country"].astype(str) + "\n"
    + "Title: " + df["Legal_Document_Title"].astype(str) + "\n"
    + "Type: " + df["Document_Type"].astype(str) + "\n"
    + "Year: " + df["Publication_Year"].astype(str) + "\n"
    + "Summary: " + df["Summary"].astype(str) + "\n"
    + "Link: " + df["Legal_Document_Link"].astype(str)
)
texts = df["content"].tolist()


embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.from_texts(texts, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


llm = ChatOllama(model="llama3")
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type="stuff")


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    try:
        user_input = request.json.get("question", "")
        if not user_input.strip():
            return jsonify({"answer": "Please enter a question."})
        response = qa_chain.run(user_input)
        return jsonify({"answer": response})
    except Exception as e:
        return jsonify({"answer": f"Error: {str(e)}"})

if __name__ == "__main__":
    app.run(debug=True)
