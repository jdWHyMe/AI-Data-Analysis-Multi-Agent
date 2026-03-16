from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from api.schemas import AgentRequest, AgentResponse
from main import run_agent
import os

router = APIRouter()

REPORT_DIR = "report_output"
CSV_FILE = "flux_output.csv"

@router.post("/agent", response_model=AgentResponse)
def run_agent_endpoint(payload: AgentRequest):
    try:
        query = f"Can you use the tools you can access to do this {payload.query} for me"
        result = run_agent(query)
        return AgentResponse(response=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/download-csv")
def download_csv():
    if not os.path.exists(CSV_FILE):
        raise HTTPException(status_code=404, detail="CSV not found")

    return FileResponse(
        path=CSV_FILE,
        media_type="text/csv",
        filename="flux_output.csv"
    )
@router.get("/download-Flex-events-csv")
def download_csv():
    if not os.path.exists("flex_events_detected.csv"):
        raise HTTPException(status_code=404, detail="CSV not found")

    return FileResponse(
        path="flex_events_detected.csv",
        media_type="text/csv",
        filename="flex_events_detected.csv"
    )

@router.get("/download-pdf")
def download_csv():
    if not os.path.exists("agent_analytics_report.pdf"):
        raise HTTPException(status_code=404, detail="PDF not found")

    return FileResponse(
        path="agent_analytics_report.pdf",
        media_type="pdf",
        filename="agent_analytics_report.pdf"
    )

@router.get("/report")
def get_report():
    json_path = os.path.join(REPORT_DIR, "report_summary.json")

    if not os.path.exists(json_path):
        raise HTTPException(status_code=404, detail="Report not found")

    return {
        "data": "/report/data",
        "graphs": [
            "/report/graph/all_series_plot.html",
            "/report/graph/importance_histogram.html",
            "/report/graph/importance_pie_chart.html",
            "/report/graph/mean_vs_volatility.html",
        ]
    }


@router.get("/report/data")
def get_report_json():
    file_path = os.path.join(REPORT_DIR, "report_summary.json")

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="JSON report missing")

    return FileResponse(
        path=file_path,
        media_type="application/json",
        filename="report_summary.json"
    )

@router.get("/report/graph/{filename}")
def get_report_graph(filename: str):
    file_path = os.path.join(REPORT_DIR, filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Graph not found")

    return FileResponse(
        path=file_path,
        media_type="text/html",
        filename=filename
    )
