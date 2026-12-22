"""Audit saved indicators without downloading new geospatial inputs."""
import json
from pathlib import Path


def verify(result):
    total, estimated = result["tracts_total"],result["tracts_with_estimate"]
    if not 0<estimated<=total or sum(result["lisa_counts"].values())!=estimated:
        raise ValueError("Coverage and local spatial classes differ")
    breaks = result["class_breaks_usd"]
    if len(breaks)!=len(result["class_ratios"]) or sorted(set(breaks))!=breaks:
        raise ValueError("Invalid map classes")
    if not 0<=result["gini_household_mixture"]<=1:
        raise ValueError("Gini coefficient out of range")
    return f"{estimated} of {total} tracts have simulated estimates. {total-estimated} remain unestimated."


if __name__=="__main__":
    path=Path(__file__).parent/"household-income/output/summary_statistics.json"
    print(verify(json.loads(path.read_text(encoding="utf8"))))
