AI Data Analysis Agent System
An LLM-powered multi-agent analytics system that converts natural language questions into data queries, performs analysis, generates visualizations, and produces structured reports.
The system uses a LangGraph-based agent architecture to coordinate multiple specialized agents that interact with data sources such as InfluxDB, perform statistical analysis, generate graphs, and compile results into a final report.
The project integrates modern AI tooling including Ollama, LangChain, FastAPI, ChromaDB, and Pandas to create a modular and extensible analytics pipeline.

Running the Project:
1 Install Dependencies
pip install -r requirements.txt

2 Start Ollama
Ensure Ollama is running locally.
Example:
ollama run llama3

3 Start the API Server
uvicorn api_server:app --reload
Server will start on:
http://localhost:8000

4 Send a Query
Example request:
curl -X POST http://localhost:8000/query \
-H "Content-Type: application/json" \
-d '{"query":"show sensor anomalies"}'

create .env file:

INFLUX_TOKEN = ""
INFLUX_ORG = ""
INFLUX_URL = ""

Architecture Overview
The system follows a supervisor / worker agent pattern.
The Main Agent acts as a controller that interprets the user request and decides which specialized agent should be called.
Agents
Main Agent
Orchestrates the workflow

Decides which tools/agents should run
Maintains the global agent state
Builds the final report

Flux Agent
Converts natural language into InfluxDB Flux queries
Retrieves time-series data from InfluxDB

Data Analyst Agent
Performs statistical analysis on retrieved datasets

Generates analysis plans and insights

Graphing Agent
Generates plots and visualizations

Saves graphs to the Graphs/ directory
System Workflow
User sends a query through the API.
The Main Agent interprets the request.
The system retrieves relevant schema information from ChromaDB vector storage.

The agent decides which tools to run:
Flux Agent → retrieve data
Data Analyst Agent → analyze dataset
Graphing Agent → generate visualizations

Tool outputs are stored in the Agent State.
The Report Builder compiles all outputs into a final report.

Technology Stack
AI / LLM
Ollama
Llama 3
LangChain
LangGraph
Backend
FastAPI
Uvicorn
Data & Analysis
Pandas
NumPy
Scikit-learn
InfluxDB
Flux query language
Vector Database
ChromaDB

Visualization
Plotly

Matplotlib
Vector Search (Schema Retrieval)
The system uses ChromaDB to store metadata about database schema paths.
When a user asks a question:
The query is embedded

Relevant schema paths are retrieved

These paths are injected into the prompt

The LLM uses them to construct correct queries

This significantly improves query accuracy.
Graph Generation
Graphs are automatically generated based on the analysis plan returned by the Data 

Analyst Agent.
Supported plot types include:
Line plots
Bar charts
Scatter plots
Histograms
Graphs are saved to:
Graphs/

Example Query
Example user request:
Show the power usage trends for the last hour and highlight anomalies.
Execution pipeline:
User Query
  ↓
Main Agent
  ↓
Flux Agent (retrieve data)
  ↓
Data Analyst Agent (analyze data)
  ↓
Graph Agent (generate visualizations)
  ↓
Report Builder
  ↓
Final Report

Running the Project:
1 Install Dependencies
pip install -r requirements.txt

2 Start Ollama
Ensure Ollama is running locally.
Example:
ollama run llama3

3 Start the API Server
uvicorn api_server:app --reload
Server will start on:
http://localhost:8000

4 Send a Query
Example request:
curl -X POST http://localhost:8000/query \
-H "Content-Type: application/json" \
-d '{"query":"show sensor anomalies"}'

Future Improvements
Potential improvements include:
Streaming agent responses
Interactive dashboards
More advanced anomaly detection
Multi-database support
Real-time monitoring
Autonomous agent planning

Why This Project Matters
This project demonstrates:
Multi-agent AI system design


LLM tool orchestration
Vector search integration
Automated data analysis pipelines
AI-driven report generation
It serves as an example of production-style AI agent architecture.


