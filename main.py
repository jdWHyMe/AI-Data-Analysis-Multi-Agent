from agents.main_agent import agent
from langchain_core.messages import HumanMessage
#function for running the main agent
def run_agent(user_input: str) -> str:
    try:
        #Intialize the agent state 
        initial_state = {
            "messages": [HumanMessage(content = user_input)],
            "tool_outputs": [],
            "pending_tools": [],
            "graph_outputs": [],
            "data_ready": False,
            "analysis_done": False,
            "graphs_generated": False,
            "report_generated": False,
        }

        result = agent.invoke(
            initial_state, config={"recursion_limit": 15}
        )
        print(f"The agents final response: {result}")
        return result["messages"][-1].content
    except Exception as e:
        return f"Error: {str(e)}"


