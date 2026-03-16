from reportlab.lib.pagesizes import LETTER, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image
)
from reportlab.lib import colors
import os
import json
import statistics

OUTPUT_FILE = "agent_analytics_report.pdf"
REPORT_JSON = "report_output/report_summary.json"
GRAPH_DIR = "report_output"

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 48

def build_report():

    with open(REPORT_JSON, "r") as f:
        data = json.load(f)

    total_series = len(data)
    avg_mean = round(statistics.mean(d["Mean"] for d in data), 2)
    avg_cv = round(statistics.mean(d["CV"] for d in data), 2)
    avg_importance = round(statistics.mean(d["Importance"] for d in data), 2)
    total_anomalies = sum(d["Anomalies"] for d in data)

    doc = SimpleDocTemplate(
        OUTPUT_FILE,
        pagesize=A4,
        rightMargin=MARGIN,
        leftMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="TitleStyle",
        fontSize=18,
        spaceAfter=12,
        leading=22
    ))

    styles.add(ParagraphStyle(
        name="KPI",
        fontSize=10,
        leading=14
    ))

    story = []

    story.append(Paragraph("Agent Analytics Report", styles["TitleStyle"]))
    story.append(Paragraph(
        "Automated analysis of flex events and time-series behavior.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 16))

    kpi_table = Table(
        [
            ["Total Series", total_series],
            ["Average Mean", avg_mean],
            ["Average CV", avg_cv],
            ["Avg Importance", f"{avg_importance}%"],
            ["Total Anomalies", total_anomalies],
        ],
        colWidths=[120, 80]
    )

    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONT", (0, 0), (-1, -1), "Helvetica"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ]))

    main_graph_path = os.path.join(GRAPH_DIR, "all_series_plot.png")

    main_graph = (
        Image(main_graph_path, width=300, height=180)
        if os.path.exists(main_graph_path)
        else Paragraph("Main graph not available", styles["Italic"])
    )

    top_table = Table(
        [[kpi_table, main_graph]],
        colWidths=[200, 320]
    )

    top_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))

    story.append(top_table)
    story.append(Spacer(1, 20))

    graph_files = [
        "importance_histogram.png",
        "importance_pie_chart.png",
        "mean_vs_volatility.png",
    ]

    graph_cells = []

    for g in graph_files:
        path = os.path.join(GRAPH_DIR, g)
        if os.path.exists(path):
            graph_cells.append(Image(path, width=180, height=140))
        else:
            graph_cells.append(Paragraph("Graph missing", styles["Italic"]))

    graph_row = Table(
        [graph_cells],
        colWidths=[180, 180, 180]
    )

    graph_row.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    story.append(Paragraph("Analytical Visualizations", styles["Heading2"]))
    story.append(Spacer(1, 8))
    story.append(graph_row)
    story.append(Spacer(1, 20))

    story.append(Paragraph("Key Insights", styles["Heading2"]))
    story.append(Spacer(1, 6))

    for series in data[:5]:
        story.append(Paragraph(
            f"<b>Series {series['Series']} ({series['Severity']} severity)</b>",
            styles["Normal"]
        ))
        for insight in series.get("Insights", []):
            story.append(Paragraph(f"- {insight}", styles["Normal"]))
        story.append(Spacer(1, 6))

    doc.build(story)

    return f"PDF report created: {OUTPUT_FILE}"
