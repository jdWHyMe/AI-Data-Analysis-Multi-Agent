from langchain.chat_models import init_chat_model
from langchain_core.messages import ToolMessage, AIMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from agents.agent_state import AgentState
from tools.main_tools import TOOLS, run_flux_report
from vector import schema_vector_store
import re


TOOL_REGISTRY = {tool.name: tool for tool in TOOLS}

SYSTEM_PROMPT = (
"""
You are a supervisor routing agent.
You must treat Data Analyst output as a PLAN, not prose.
All graph generation must follow the analyst plan exactly.

Your ONLY job is to select exactly ONE sub-agent tool and call it.
You are NOT allowed to respond with natural language.
You MUST return a tool call in every response.

The sub-agent will resolve missing details.

Do NOT attempt to fully resolve schemas yourself.

DO NOT ask the user for more information.
DO NOT explain your reasoning.
DO NOT answer the question directly.

Use run_Report_Builder ONLY when:
- All required data tools have completed
- The Data Analyst agent has provided insights
- Any recommended graphs have been generated

The report builder is ALWAYS the final tool call.
After calling run_Report_Builder, the workflow must end.

Sub Agents:

Use for time-series data, metrics, or terms like measurements:
run_Flux_agent(
  paths: List [bucket: str, measurement_type: Literal["measurement", "tag_values"], measurement: str, dimension_type: Literal["field", "tag"], key: str]
  user_query: str,
  main_agents_instructions: str,
  time_range: str,
  unit_serial: Default to 'None'
)

Use for generating a report or giving insight for data, used whenever a user is asking for analysis or reports on data
run_Data_Analyst_agent(query: str)

Use for generating anything to do with flex events 
run_Flex_detector()

Use when the user asks about Kwetta , background information, or general context then they want you to use get_stored_info and give the full user query:
get_stored_info(
  user_input: str
)

Use when user wants a pdf report
run_PDF_builder()

"""
)
#Intializing llm and binding tools to the llm
raw_llm = init_chat_model("llama3-groq-tool-use:latest", temperature=0.1, model_provider="ollama")
raw_llm= raw_llm.bind_tools(TOOLS)

#helper function for extracting valid json from agents responses
def extract_json_block(text: str) -> str:
   if not text:
      raise ValueError("Empty response")

   match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
   if match:
      return match.group(1)

   match = re.search(r"(\{.*\})", text, re.DOTALL)
   if match:
      return match.group(1)

   raise ValueError("No JSON object found in response")

def llm_node(state: AgentState):
   
   last_user_msg = state["messages"][0].content

   additional_info = schema_vector_store.similarity_search(last_user_msg, k=3)
   schema_path = "\n".join(doc.page_content for doc in additional_info)
   print(f" here is the schema path : {schema_path}")

   previous_outputs = "\n".join(state.get("tool_outputs", []))

   system_msg = {
      "role": "system",
      "content": f"""
   {SYSTEM_PROMPT} 
   Here are the most relevant InfluxDB schema paths for the user's query: {schema_path}

   Previous tool outputs:
   {previous_outputs}

   Instructions:
   1. Review all previous tool outputs.
   2. If they include visualizations or follow-up actions, generate tool calls for the appropriate tools.
   3. Always produce tool calls in the format expected by the agent framework.
   """
   }

   response = raw_llm.invoke([system_msg] + state['messages'])

   return {"messages": state["messages"] + [response]}

#node for generating reports based on the responses of the agents
def report_builder_node(state: AgentState):
    result = run_flux_report(
        csv_path="flux_output.csv",
        output_dir="report_output"
    )

    print(result)

    return {
        "report_metadata": result,
        "report_generated": True,
        "messages": state["messages"] + [
            AIMessage(
                content=(
                    f"Flux report generated successfully.\n"
                    f"Report path: {result['report_path']}\n"
                    f"Series analyzed: {result['series_analyzed']}"
                )
            )
        ]
    }


#Routing node to decide when to excute tool calls or to end 
def router(state: AgentState):
   last_msg = state["messages"][-1]

   print(f"Router to : {last_msg}")
   #print(state.get("pending_tools"))
   if state.get("pending_tools"):
      return "tools"
    
   if getattr(last_msg, "tool_calls", None):
      return "tools"
   
   if state.get("last_tool") == "run_Flux_agent":
      return "report"
   
   return "end"

tool_node = ToolNode(TOOLS)

#Execute tool calls and add tool responses to the state
def tools_node(state: AgentState):
   messages = list(state["messages"])
   tool_outputs = list(state.get("tool_outputs", []))
   pending = list(state.get("pending_tools", []))

   #check if there are still tools to call
   if pending:
      tool_call = pending.pop(0)
   else:
      last_msg = messages[-1]
      tool_calls = last_msg.tool_calls

      tool_call = tool_calls[0]
      pending.extend(tool_calls[1:])

   tool_name = tool_call["name"]
   tool_args = tool_call["args"]
   tool = TOOL_REGISTRY[tool_name]
   result = tool.invoke(tool_args)

   if tool_name == "run_Data_Analyst_agent":
      plan = result
      state["analysis_plan"] = plan
   
   tool_message = ToolMessage(
      content=str(result),
      tool_call_id=tool_call["id"],
      name=tool_name
   )

   tool_outputs.append(
      f"### Tool: {tool_name}\n{result}"
   )

      # Example: printing all tool calls
   for output in tool_outputs:
      print("-" * 40)
      print(f"here is the output : {output}")
      print("-" * 40)


   return {
      "messages": messages + [tool_message],
      "tool_outputs": tool_outputs,
      "last_tool": tool_name,
      "pending_tools": pending,
      "analysis_plan": state.get("analysis_plan")

   }

# with langgraph build state based agents graph
builder = StateGraph(AgentState)
#setup nodes
builder.add_node('raw_llm', llm_node)
builder.add_node('tools', tools_node)
builder.add_node("report", report_builder_node)
#graphs flow
builder.add_edge(START, 'raw_llm')
builder.add_edge('tools', 'raw_llm')
builder.add_edge("report", END)
#conditional edge based on what llm returns
builder.add_conditional_edges(
    "raw_llm",
    router,
    {
        "tools": "tools",
        "report": "report",
        "end": END
    }
)
#compile the agent 
agent= builder.compile()
