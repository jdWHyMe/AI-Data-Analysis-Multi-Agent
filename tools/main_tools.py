from vector import vector_store
from agents.flux_agent import flux_agent
from agents.data_analyst_agent import data_agent
from tools.flex_event_detector import runFlexEvent
from tools.flux_report import run_flux_report
from pdf_builder import build_report
from langchain_core.tools import tool
from agents.agent_state import FluxAgentInput,FluxPath
from typing import List
import json


def extract_json_message(messages):
    for msg in reversed(messages):
        content = msg.content
        if isinstance(content, str):
            text = content.strip()
            if text.startswith("{") and text.endswith("}"):
                return text
    return "{}"

@tool
def run_PDF_builder():
    """Tool for generating pdf reports"""
    try:
        print("________________run_PDF_builder_______________")
        result = build_report()
        print("________________run_PDF_builder_______________")
    except Exception as e:
        return f"Error: {str(e)}"

    return result

#Tool functions that invoke the various agents
@tool(args_schema=FluxAgentInput)
def run_Flux_agent(paths: List[FluxPath],user_query: str , main_agents_instructions: str, time_range: str, unit_serial: str) -> str:
    """Give users query then Run flux agent with a users query to generate a flux query and retrieve data from influxDB translates natural language query to flux query and then retrieve data,parse in the complete natural language query"""
    try:
        print("________________run_Flux_agent_______________")
        print(f'path : {paths}, {user_query}, {main_agents_instructions}, {time_range}, {unit_serial}')
        schema_context = "\n".join(
            f"- bucket: {p.bucket}, {p.measurement_type}: {p.measurement}, {p.dimension_type}: {p.key}"
            for p in paths
        )

        system_prompt = f"""
    {main_agents_instructions}
    here are the following schema paths to help generate a valid flux query and pass it to the get_influx_data tool:
    {schema_context}

    and here is the time range {time_range}
    and here is the units serial number {unit_serial}
    
    """
        result = flux_agent.invoke(
            {
                "messages": [
                    {"role":"system", "content":system_prompt},
                    {"role":"user", "content":user_query}                   
                ]
            },
            config={"recursion_limit": 15}
        )
        
        print(f" flux agents response : {result}")
        print("________________run_Flux_agent_______________")
        return result["messages"][-1].content
    
    except Exception as e:
        return f"run_Flux_agent Error: {str(e)}"

@tool
def run_Data_Analyst_agent(query: str) -> str:
    """
    Generates an analysis plan in JSON.
    """
    print("________________run_Data_Analyst_agent_______________")
    path = "report_output/report_summary.json"
    with open(path, "r") as f:
        json_data = json.load(f)
    result = data_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": f"can you perform a analysis and on this data \njson: {json_data}"}
            ]
        }
    )
    response = result["messages"]
    print(f"data analysts response {response}")
    print("________________run_Data_Analyst_agent_______________")
    return response
 
@tool
def get_stored_info(user_input: str) -> str:
    """Get additional context and information from a vector data base, use when getting additional context quick"""
    try:
        print("________________get_stored_info_______________")
        vector_query = f"the users query is {user_input}"
        docs = vector_store.similarity_search(vector_query, k=5)

        results = "\n".join(f"- {doc.page_content[:300]}" for doc in docs)

        #print(results)
        print("________________get_stored_info_______________")
    except Exception as e:
        return f"Error: {str(e)}"

    return results

@tool
def run_flux_report_tool(
    csv_path: str,
    output_dir: str,
    importance_threshold: float = 0.0
) -> dict:
    """
    Generate a deterministic time-series analytics report from an Influx CSV.
    """
    print("________________run_flux_report_tool_______________")
    response = run_flux_report(
        csv_path=csv_path,
        output_dir=output_dir,
        importance_threshold=importance_threshold
    )
    print("________________run_flux_report_tool_______________")
    return response

@tool 
def run_Flex_detector() -> str:
    """Tool for building a report for when flex events occur"""
    print("________________run_Flex_detector_______________")
    response = runFlexEvent()
    print("________________run_Flex_detector_______________")
    return response 

TOOLS = [get_stored_info,run_Flux_agent, run_Data_Analyst_agent, run_Flex_detector, run_PDF_builder]