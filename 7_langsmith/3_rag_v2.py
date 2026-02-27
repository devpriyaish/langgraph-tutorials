import os

from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import traceable

load_dotenv()


os.environ['LANGCHAIN_PROJECT'] = 'RAG Chatbot'

PDF_PATH = "The Data Warehouse Toolkit Modified.pdf"

# 1. Load PDF
@traceable(name="load_pdf", tags=['pdf', 'load'], metadata={'path': PDF_PATH})
def load_pdf(path: str):
  loader = PyPDFLoader(PDF_PATH)
  return loader.load()

# 2. Split into chunks
@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
  text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
  return text_splitter.split_documents(docs)

# 3. Embed + Index
@traceable(name="build_vectorstore")
def build_vectorstore(splits):
  embeding = OpenAIEmbeddings(model="text-embedding-3-small")
  vector_store = FAISS.from_documents(splits, embeding)
  return vector_store
  # retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
  docs = load_pdf(pdf_path)
  splits = split_documents(docs)
  vector_store = build_vectorstore(splits)
  return vector_store

# 4. Prompt
prompt = ChatPromptTemplate.from_messages([
  ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
  ("human", "Question:{question} \n\n Context:{context}"),
])

# 5. Chain
llm = ChatOpenAI(model='gpt-4o-mini', temperature=0)

def format_docs(docs):
  return "\n".join(d.page_content for d in docs)

# New
vector_store = setup_pipeline(PDF_PATH)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

parallel = RunnableParallel({
  "context": retriever | RunnableLambda(format_docs),
  "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()

# 6. Ask Question
print("PDF RAG ready. Ask a qustion about the Data Warehouse Toolkit.")
q = input("Your question: ").strip()

# New
config = {"run_name": "pdf_rag_query"}

result = chain.invoke(q, config=config)
print("Answer: ", result)