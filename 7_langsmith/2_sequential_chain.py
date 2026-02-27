import os

from dotenv import load_dotenv

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()


os.environ['LANGCHAIN_PROJECT'] = 'Sequential Chain'

prompt1 = PromptTemplate(
  template="Generate a detailed report on {topic}",
  input_variables=["topic"]
)

prompt2 = PromptTemplate(
  template="Summarize the report: {report}",
  input_variables=["report"]
)

model1 = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
model2 = ChatOpenAI(model="gpt-4o", temperature=0.5)

parser = StrOutputParser()

chain = prompt1 | model1 | prompt2 | model2 | parser

config = {
  'run_name': 'Sequential Chain',
  'tags': ['llm_app', 'report_generation', 'summarization'],
  'metadata': {'model1': model1.model_name, 'model2': model2.model_name, 'parser': parser.__class__.__name__}
}

result = chain.invoke({"topic": "The capital of Spain"}, config=config)

print(result)