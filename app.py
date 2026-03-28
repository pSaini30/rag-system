import os
from dotenv import load_dotenv
from langchain_community.document_loaders import Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_community.vectorstores import FAISS

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

docs = []
#========================
# 1. Load DOCX files
#========================
for file in os.listdir("data/docs"):
    if file.endswith(".docx"):
        loader = Docx2txtLoader(f"data/docs/{file}")
        docs.extend(loader.load())

#========================
# 2. Split into chunks
#=========================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)

print(f"Loaded {len(chunks)} chunks")

#========================
# 3. Embeddings + vector DB
#=========================
# embedding = OllamaEmbeddings(model="nomic-embed-text")
# vectorstore = FAISS.from_documents(chunks, embedding)

# print("Vector store created")

embedding = OllamaEmbeddings(model="nomic-embed-text")

vector_path = "vectorstore"

faiss_file = os.path.join(vector_path, "index.faiss")
pkl_file = os.path.join(vector_path, "index.pkl")

if os.path.exists(faiss_file) and os.path.exists(pkl_file):
    print("Loading existing vectorstore...")
    vectorstore = FAISS.load_local(
        "vectorstore",
        embedding,
        allow_dangerous_deserialization=True
    )
else:
    print("Creating new vectorstore...")
    vectorstore = FAISS.from_documents(chunks, embedding)
    vectorstore.save_local("vectorstore")
    print("Vector store saved locally")

#========================
# 4. LLM
#=========================

llm = ChatOllama(model="phi3")

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 6, "fetch_k": 10}
)
#========================
# 5. RAG Chain
#=========================

prompt_template = """
You are a helpful assistant.

Use the provided context to answer the question.

Context:
{context}

Question:
{question}

Instructions:
- Use the context as the primary source
- If the answer is partially available, answer as much as possible
- If not found, say "I don't have enough information from the provided documents"
- Keep answer clear and structured

Answer:
"""
PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type_kwargs={"prompt": PROMPT},
    return_source_documents=True
)
print("RAG chain created")
#========================
# 6. Chat loop
#========================

while True:
    query = input("Ask: ")

    if query.lower() == "exit":
        break

    result = qa.invoke({"query": query})
    docs = retriever.get_relevant_documents(query)

    for d in docs:
        print("\n--- Retrieved ---")
        print(d.page_content[:200])

    print("\nAnswer:", result["result"])

    print("\nSources:")
    for doc in result["source_documents"]:
      print(doc.metadata)
   