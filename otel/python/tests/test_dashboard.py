"""The Grafana dashboard asks only for metrics and attributes of the contract."""

from __future__ import annotations

import json
import re
from pathlib import Path

OTEL = Path(__file__).parents[2]


def _prometheus(name: str) -> str:
    return re.sub(r"\W", "_", name)


def test_dashboard_names() -> None:
    cases = json.loads((OTEL / "vectors.json").read_text())["cases"]
    metrics: set[str] = set()
    labels = {"job", "le"}
    for case in cases:
        for m in case["expected"]["measurements"]:
            name = _prometheus(m["name"])
            unit = "_seconds" if m["unit"] == "s" else ""
            metrics |= (
                {f"{name}{unit}_total"}
                if m["instrument"] == "counter"
                else {f"{name}{unit}_{part}" for part in ("bucket", "count", "sum")}
            )
            labels |= {_prometheus(key) for key in m["attributes"]}

    dashboard = json.loads((OTEL / "grafana" / "llm-client.json").read_text())
    queries = [t["expr"] for panel in dashboard["panels"] for t in panel["targets"]]
    queries += [v["query"]["query"] for v in dashboard["templating"]["list"][1:]]
    for query in queries:
        used = set(re.findall(r"\b((?:gen_ai|io_descoped)\w+)\{", query))
        used |= set(re.findall(r"^label_values\((\w+)", query))
        assert used, query
        assert used <= metrics, query
        matched = set(re.findall(r"(\w+)\s*(?:=~|!~|!=|=)\s*\"", query))
        for group in re.findall(r"by \(([^)]*)\)", query):
            matched |= {label.strip() for label in group.split(",")}
        matched |= set(re.findall(r"^label_values\(.*, (\w+)\)$", query))
        assert matched <= labels, query
