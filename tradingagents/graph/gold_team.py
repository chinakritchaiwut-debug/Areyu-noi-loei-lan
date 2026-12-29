"""Gold analysis graph. Only audited prices enter this graph, never an MT5 handle."""

import json
import operator
import re
from copy import deepcopy
from datetime import UTC, datetime
from functools import partial
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from tradingagents.agents import gold
from tradingagents.gold_verify import verified_snapshot

ANALYSTS = {
    "technical": gold.technical,
    "news": gold.news,
    "macro": gold.macro,
    "bull": partial(gold.research, bullish=True),
    "bear": partial(gold.research, bullish=False),
}
LABELS = {
    "technical": "Technical Analysis Agent",
    "news": "News & Sentiment Agent",
    "macro": "Macroeconomic Agent",
    "bull": "Bull Researcher",
    "bear": "Bear Researcher",
    "risk": "Risk Management Agent",
    "manager": "Trading Manager Agent",
}


class TeamState(TypedDict):
    snapshot: dict
    reports: Annotated[dict, operator.or_]


def run_node(state, name, agent):
    started = datetime.now(UTC)
    try:
        if name == "manager":
            result = agent(deepcopy(state["reports"]))
        elif name == "risk":
            result = agent(deepcopy(state["snapshot"]), deepcopy(state["reports"]))
        else:
            result = agent(deepcopy(state["snapshot"]))
        if not isinstance(result["summary"], str) or not isinstance(result["source"], str):
            raise ValueError("Invalid report")
        if result["status"] not in ("OK", "MISSING", "STALE", "REVIEW"):
            raise ValueError("Invalid status")
        json.dumps(result["evidence"], allow_nan=False)
    except Exception as error:
        # SDK exceptions can contain credentials or request parameters.
        result = gold.report(name, "วิเคราะห์ไม่สำเร็จ", {"error_type": type(error).__name__}, "ERROR")
    record = {key: result[key] for key in ("source", "summary", "status", "evidence")}
    record["started_utc"] = started.isoformat()
    record["finished_utc"] = datetime.now(UTC).isoformat()
    return {"reports": {name: record}}


def analyze(audit, frames, spread, extra_agents=None):
    if audit["status"] != "PASS" or not audit["demo_connected"] or audit["symbol"] != "XAUUSD":
        raise ValueError("Requires a verified XAUUSD Demo snapshot.")
    agents = dict(ANALYSTS)
    for name, agent in (extra_agents or {}).items():
        if name in {*agents, "manager", "risk", "snapshot", "reports"} or not re.fullmatch(
            r"[a-z][a-z0-9_]*", name
        ):
            raise ValueError("Invalid or duplicate agent name.")
        agents[name] = agent
    graph = StateGraph(TeamState)
    for name, agent in {**agents, "risk": gold.risk, "manager": gold.manager}.items():
        graph.add_node(name, partial(run_node, name=name, agent=agent))
    for name in agents:
        graph.add_edge(START, name)
    graph.add_edge(list(agents), "risk")
    graph.add_edge("risk", "manager")
    graph.add_edge("manager", END)
    prices = {name: [bars[t] for t in sorted(bars)] for name, bars in frames.items()}
    snapshot = {"prices": prices, "audit": audit, "spread": spread}
    final = graph.compile().invoke({"snapshot": snapshot, "reports": {}})
    reports = final["reports"]
    return {name: reports[name] for name in [*agents, "risk", "manager"]}


def run_team(mt5, terminal, symbol, offset_hours, output):
    if output.exists():
        raise ValueError("Use a new output directory for each run.")
    audit, frames, spread = verified_snapshot(mt5, terminal, symbol, offset_hours)
    reports = {}
    if audit["status"] == "PASS":
        reports = analyze(audit, frames, spread)
    complete = bool(reports) and all(r["status"] == "OK" for r in reports.values())
    result = {
        "status": "COMPLETE" if complete else "REVIEW",
        "as_of_utc": audit["verified_at_utc"],
        "execution_allowed": False,
        "agent_status": {name: r["status"] for name, r in reports.items()},
    }
    lines = ["# XAUUSD · Tickmill Demo", "", f"UTC {result['as_of_utc']} · {result['status']}",
             "", "วิเคราะห์ข้อมูลเท่านั้น · ปิดการส่งคำสั่งซื้อขาย"]
    if not reports:
        lines.append("ข้อมูลราคาไม่ผ่านการตรวจ โปรดตรวจ audit ใน evidence.json")
    for name in ("manager", "risk", *ANALYSTS):
        if name not in reports:
            continue
        r = reports[name]
        lines.extend(["", f"## {LABELS[name]} · {r['status']}", "", r["summary"].replace("\n", "\n\n")])
    lines.extend(["", "## ขอบเขตข้อมูล", "",
                  "REVIEW หมายถึงมีข้อมูลที่ต้องตรวจเพิ่ม ผลวิเคราะห์นี้ใช้กฎคำนวณในเครื่อง "
                  "ประเมินจากคำในหัวข่าวภาษาอังกฤษที่พบภายใน 48 ชั่วโมง "
                  "และใช้ข้อมูลเศรษฐกิจล่าสุดที่มีวันสังเกตก่อนวันตรวจ "
                  "ค่าเปลี่ยนแปลงอัตราดอกเบี้ยในวงเล็บมีหน่วยเป็นจุดเปอร์เซ็นต์",
                  "", "แหล่งข้อมูล [Yahoo Finance](https://finance.yahoo.com/) · "
                  "[DGS10](https://fred.stlouisfed.org/series/DGS10) · "
                  "[DTWEXBGS](https://fred.stlouisfed.org/series/DTWEXBGS) · "
                  "[DFF](https://fred.stlouisfed.org/series/DFF)"])
    payload = json.dumps({**result, "audit": audit, "reports": reports}, indent=2,
                         ensure_ascii=False, allow_nan=False)
    output.mkdir(parents=True)
    (output / "evidence.json").write_text(payload, encoding="utf-8")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
