from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from tools.flux_tools import FLUX_TOOLS
from vector import vector_store, schema_vector_store

#Retrieve information about influx and the flux language 
flux_context_query = "Flux query language"
flux_context = vector_store.similarity_search(flux_context_query, k=3)

SYSTEM_PROMPT = (
f"""
System prompt describing agents role and any important information the agent might need to perform the task.

"""
)
#Initialize llm and create agent
llm = ChatOllama(model= "llama3.1:8b", temperature=0.2)
flux_agent = create_agent(llm, FLUX_TOOLS, system_prompt=SYSTEM_PROMPT)