import os

from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


os.environ['LANGCHAIN_PROJECT'] = 'RAG Chatbot'

PDF_PATH = "7_langsmith/The Data Warehouse Toolkit Modified.pdf"

# 1. Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# 2. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = text_splitter.split_documents(docs)

# 3. Embed + Index
embeding = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeding)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 4. Prompt
prompt = ChatPromptTemplate.from_messages([
  ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
  ("human", "Question:{question} \n\n Context:{context}"),
])

# 5. Chain
llm = ChatOpenAI(model='gpt-4o-mini', temperature=0)

def format_docs(docs):
  return "\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
  "context": retriever | RunnableLambda(format_docs),
  "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()

# 6. Ask Question
print("PDF RAG ready. Ask a qustion about the Data Warehouse Toolkit.")
q = input("Your question: ")
result = chain.invoke(q.strip())
print("Answer: ", result)