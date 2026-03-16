import streamlit as st
import requests
from streamlit.components.v1 import html

API_BASE = "<localhost or api>"

st.set_page_config(
    page_title="Agent Analytics Dashboard",
    layout="wide"
)

st.markdown("""
<style>
iframe {
    border-radius: 8px;
    border: none;
}
.sidebar-chat {
    font-size: 0.9rem;
    line-height: 1.4;
}
</style>
""", unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.title("💬 Agent History")

    if st.button("🧹 Clear history"):
        st.session_state.chat_history = []

    st.divider()

    if not st.session_state.chat_history:
        st.caption("No interactions yet")
    else:
        for i, entry in enumerate(reversed(st.session_state.chat_history), 1):
            st.markdown(
                f"""
                <div class="sidebar-chat">
                <strong>🧑 You:</strong><br>{entry["query"]}<br><br>
                <strong>🤖 Agent:</strong><br>{entry["response"]}
                </div>
                <hr>
                """,
                unsafe_allow_html=True
            )

def render_plotly_html(html_content: str, height: int = 420):
    html(
        f"""
        <div style="height:{height}px;">
            {html_content}
            <script>
                window.addEventListener("load", function() {{
                    if (window.Plotly) {{
                        Plotly.Plots.resize(document.body);
                    }}
                }});
            </script>
        </div>
        """,
        height=height + 40,
        scrolling=False
    )

st.title("🔍 Agent Analytics Dashboard")

st.header("🤖 Run Agent")

query = st.text_area(
    "Enter a query for the agent",
    height=120,
    placeholder="Analyze flex events for January and generate report"
)

if st.button("Run Agent"):
    if not query.strip():
        st.warning("Please enter a query")
    else:
        with st.spinner("Running agent..."):
            resp = requests.post(
                f"{API_BASE}/agent",
                json={"query": query}
            )

        if resp.status_code == 200:
            agent_response = resp.json()["response"]

            st.success("Agent completed")
            st.text_area(
                "Agent Response",
                agent_response,
                height=200
            )

            st.session_state.chat_history.append({
                "query": query,
                "response": agent_response
            })

        else:
            st.error(resp.text)

st.divider()

st.header("📊 Generated Report")

if st.button("Load Report"):
    report_resp = requests.get(f"{API_BASE}/report")

    if report_resp.status_code != 200:
        st.error("No report available yet")
    else:
        report = report_resp.json()
        graphs = report.get("graphs", [])

        kpi_col, main_col = st.columns([1, 2])

        with kpi_col:
            st.subheader("Report Metrics")

            json_resp = requests.get(f"{API_BASE}/report/data")
            if json_resp.status_code == 200:
                data = json_resp.json()

                if isinstance(data, list) and len(data) > 0:
                    import statistics

                    st.metric("Total Series", len(data))
                    st.metric("Average Mean", round(statistics.mean(d["Mean"] for d in data), 2))
                    st.metric("Average CV", round(statistics.mean(d["CV"] for d in data), 2))
                    st.metric("Average Importance", f"{round(statistics.mean(d['Importance'] for d in data), 2)}%")
                    st.metric("Total Anomalies", sum(d["Anomalies"] for d in data))
                else:
                    st.warning("Report JSON is empty or invalid")
            else:
                st.warning("Could not load report JSON")

        with main_col:
            st.subheader("📈 Time Series Overview")

            if graphs:
                r = requests.get(f"{API_BASE}{graphs[0]}")
                if r.status_code == 200:
                    render_plotly_html(r.text, height=460)
                else:
                    st.info("Main graph not available")
            else:
                st.info("No graphs generated")

        st.divider()

        st.subheader("📊 visualization")
        cols = st.columns(3)
        titles = [
            "📊 Importance Histogram",
            "🥧 Importance Breakdown",
            "📉 Mean vs Volatility Scatter plot"
        ]

        for i in range(1, 4):
            with cols[i - 1]:
                st.subheader(titles[i - 1])

                if len(graphs) > i:
                    r = requests.get(f"{API_BASE}{graphs[i]}")
                    if r.status_code == 200:
                        render_plotly_html(r.text, height=360)
                    else:
                        st.info("Graph not available")
                else:
                    st.info("Graph not generated")

st.divider()

st.header("⬇️ Download CSV")

csv_resp = requests.get(f"{API_BASE}/download-csv")

if csv_resp.status_code == 200:
    st.download_button(
        label="Download flux_output.csv",
        data=csv_resp.content,
        file_name="flux_output.csv",
        mime="text/csv"
    )
else:
    st.info("CSV not available yet")

csv_resp_01 = requests.get(f"{API_BASE}/download-Flex-events-csv")

if csv_resp_01.status_code == 200:
    st.download_button(
        label="Download flex_events_output.csv",
        data=csv_resp_01.content,
        file_name="flex_events_detected.csv",
        mime="text/csv"
    )
else:
    st.info("CSV not available yet")



st.divider()

st.header("⬇️ Download PDF")

csv_resp = requests.get(f"{API_BASE}/download-pdf")

if csv_resp.status_code == 200:
    st.download_button(
        label="Download agents report",
        data=csv_resp.content,
        file_name="agent_analytics_report.pdf",
        mime="pdf"
    )
else:
    st.info("PDF not available yet")
