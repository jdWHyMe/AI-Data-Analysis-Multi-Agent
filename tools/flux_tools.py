import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from influxdb_client import InfluxDBClient
from agents.agent_state import FluxPath
from typing import Literal

load_dotenv()

INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
ORG = os.getenv("INFLUX_ORG")
INFLUX_URL = os.getenv("INFLUX_URL")

org = ORG
token = INFLUX_TOKEN
url = INFLUX_URL

client = InfluxDBClient(
    url=url,
    token=token,
    org=org
)
#Function for constructing a flux query for retrieving data
def query_builder(
    flux_path: FluxPath,
    time_range: str,
    unit_serial: str,
    aggregate: bool = True,
    aggregate_every: str = "10m",
    aggregate_fn: str = "mean"
) -> str:
    try:
        print(f"==============Unit serial : {unit_serial}=============")

        lines = [
            f'from(bucket: "{flux_path.bucket}")',
            f'  |> range(start: {time_range})'
        ]

        if flux_path.measurement_type == "measurement":
            print("******************MEASUREMENT************************")
            lines.append(
                f'  |> filter(fn: (r) => r["_measurement"] == "{flux_path.measurement}")'
            )

            if flux_path.dimension_type == "field":
                lines.append(
                    f'  |> filter(fn: (r) => r["_field"] == "{flux_path.key}")'
                )

        elif flux_path.measurement_type == "tag_values":
            print("******************TAG_VALUES************************")
            lines.append(
                f'  |> filter(fn: (r) => r["{flux_path.measurement}"] == "{flux_path.key}")'
            )

        else:
            raise ValueError(
                f"Unsupported measurement_type: {flux_path.measurement_type}"
            )

        if unit_serial != "None":
            lines.append(
                f'  |> filter(fn: (r) => r["unit_serial"] == "{unit_serial}")'
            )
            print(f'  |> filter(fn: (r) => r["unit_serial"] == "{unit_serial}")')


        if aggregate:
            if aggregate_fn == "mean":
                lines.append(
                    f'  |> aggregateWindow(every: {aggregate_every}, fn: mean, createEmpty: false)'
                )
            else:
                raise ValueError(f"Unsupported aggregation function: {aggregate_fn}")

        return "\n".join(lines)

    except Exception as e:
        return f"Error getting data: {e}"

#function for retrieving data from influxDB
@tool 
def get_influx_data(bucket: str, measurement_type: Literal["measurement", "tag_values"], measurement: str, dimension_type: Literal["field", "tag"], key: str, time_range: str, unit_serial: str) -> str:
    """Get data from influxdb, use flux query to get data save it to output.csv then return data's path"""
    try:
        flux_path = FluxPath(bucket = bucket, measurement_type = measurement_type, measurement = measurement, dimension_type = dimension_type, key = key)
        
        agent_query = query_builder(flux_path, time_range, unit_serial)
        print(f"__________________Agent query : {agent_query}________________")
        df = client.query_api().query_data_frame(agent_query)

        if df.empty:
            print("no data returned")
        else:
            df.to_csv("flux_output.csv", index=False)
            print("Data saved to flux_output.csv")
        
        print("_______________DATA SAVED________________")
    
        return "SUCCESS: Data written to flux_output.csv"

    except Exception as e:
        return f"Error getting data: {e}"

FLUX_TOOLS = [get_influx_data]