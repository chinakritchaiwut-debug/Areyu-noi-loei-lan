"""Evidence-only XAUUSD analysts. No broker or execution tools are exposed."""

import re
from datetime import UTC, datetime, timedelta
from statistics import mean

from tradingagents.dataflows.vendors import gold as feeds

UP = re.compile(r"\b(rises?|rose|rising|gains?|gained|rall(?:y|ies|ied)|surges?|climbs?|jumps?|higher|up)\b")
DOWN = re.compile(r"\b(falls?|falling|fell|drops?|dropped|slips?|slides?|declines?|lower|tumbles?|sinks?|down)\b")


def report(source, summary, evidence, status="OK"):
    return dict(source=source, summary=summary, evidence=evidence, status=status)


def technical(snapshot):
    values = {}
    for name, bars in snapshot["prices"].items():
        close = [bar[3] for bar in bars]
        ranges = [
            max(high, prev[3]) - min(low, prev[3])
            for prev, (_, high, low, _, _) in zip(bars[-15:-1], bars[-14:])
        ]
        values[name] = {
            "end_utc": snapshot["audit"]["frames"][name]["last_end_utc"],
            "close": close[-1],
            "sma20": round(mean(close[-20:]), 3),
            "mean_true_range14": round(mean(ranges), 3),
            "change_1_bar_pct": round((close[-1] / close[-2] - 1) * 100, 4),
        }
    detail = " · ".join(
        f"{name} ปิด {v['close']:.2f} เทียบค่าเฉลี่ย 20 แท่ง {v['sma20']:.2f}"
        for name, v in values.items()
    )
    return report("MT5 Demo Bid", detail, values)


def news(snapshot):
    cutoff = datetime.fromisoformat(snapshot["audit"]["verified_at_utc"])
    items, failed = feeds.headlines()
    if len(failed) == 3:
        return report("Yahoo Finance", "ดึงข่าวไม่สำเร็จ", [], "ERROR")
    seen, headlines = set(), []
    for item in items:
        published = item["pub_date"]
        if not published or not published.tzinfo or not cutoff - timedelta(hours=48) <= published <= cutoff:
            continue
        title = " ".join(item["title"].split())
        key = re.sub(r"\W+", " ", title.casefold()).strip()
        match = re.search(r"\b(gold|bullion|xauusd)\b", key)
        if not match or key in seen or re.search(r"\b(miners?|mining|stocks?|shares?|ira)\b", key):
            continue
        seen.add(key)
        words = " ".join(key[match.end():].split()[:4])
        score = int(bool(UP.search(words))) - int(bool(DOWN.search(words)))
        if re.search(r"\b(not|may|could|might|year|forecast)\b", key) or "?" in title:
            score = 0
        headlines.append(dict(title=title, publisher=item["publisher"],
                              published_utc=published.astimezone(UTC).isoformat(), tone=score))
    if not headlines:
        return report("Yahoo Finance", "ไม่มีหัวข่าวทองคำที่ผ่านเกณฑ์ใน 48 ชั่วโมง", [], "MISSING")
    up = sum(h["tone"] == 1 for h in headlines)
    down = sum(h["tone"] == -1 for h in headlines)
    summary = f"หัวข่าว 48 ชม. มีคำบ่งชี้ขึ้น {up} ลง {down} จำแนกไม่ได้ {len(headlines) - up - down} รายการ"
    if not up + down:
        summary += " · หลักฐานไม่พอประเมินทิศทางข่าว"
    if failed:
        summary += f" · ค้นหาล้มเหลว {len(failed)} จาก 3 คำค้น"
    return report("Yahoo Finance", summary, headlines, "REVIEW" if failed or not up + down else "OK")


def macro(snapshot):
    today = datetime.fromisoformat(snapshot["audit"]["verified_at_utc"]).date()
    observations = feeds.read_fred()
    values, lines = {}, []
    status = "OK"
    for code, label in feeds.SERIES.items():
        series = observations[code]
        days = sorted(d for d in series if d < today)
        if len(days) < 2:
            status = "MISSING"
            lines.append(f"{label} ข้อมูลไม่พอ")
            continue
        previous, latest = days[-2:]
        age = (today - latest).days
        if age > 7 and status == "OK":
            status = "STALE"
        delta = round(series[latest] - series[previous], 5)
        values[code] = dict(date=str(latest), previous_date=str(previous), value=series[latest],
                            change=delta, age_days=age)
        lines.append(f"{label} {series[latest]:g} ({delta:+g}) ณ {latest}")
    if "DGS10" in values and "DTWEXBGS" in values:
        dollar = values["DTWEXBGS"]
        yield10 = values["DGS10"]
        if dollar["date"] != yield10["date"]:
            lines.append("ข้อมูลดอลลาร์และผลตอบแทนพันธบัตรต่างวัน จึงยังยืนยันการเคลื่อนไหวร่วมกันไม่ได้")
        elif dollar["change"] * yield10["change"] > 0:
            lines.append("ดอลลาร์และผลตอบแทนพันธบัตรเปลี่ยนในทิศเดียวกัน")
        else:
            lines.append("ดอลลาร์และผลตอบแทนพันธบัตรไม่มีทิศร่วมชัดเจน")
    return report(feeds.FRED, " · ".join(lines), values, status)


def research(snapshot, bullish):
    facts, lines = {}, []
    for name, bars in snapshot["prices"].items():
        recent = bars[-20:]
        higher = sum(b[1] > a[1] and b[2] > a[2] for a, b in zip(recent, recent[1:]))
        lower = sum(b[1] < a[1] and b[2] < a[2] for a, b in zip(recent, recent[1:]))
        support, counter = (higher, lower) if bullish else (lower, higher)
        facts[name] = {"support": support, "counter": counter, "mixed": 19 - higher - lower}
        lines.append(f"{name} สนับสนุน {support} สวนทาง {counter} จาก 19 คู่")
    label = "จุดสูงและต่ำยกตัว" if bullish else "จุดสูงและต่ำลดลง"
    return report("MT5 Demo Bid", label + " — " + " · ".join(lines), facts)


def risk(snapshot, reports):
    issues = {k: r["status"] for k, r in reports.items() if r["status"] != "OK"}
    spread = snapshot["spread"]
    h1 = snapshot["prices"]["H1"]
    changes = [abs(b[3] - a[3]) for a, b in zip(h1[-21:-1], h1[-20:])]
    metrics = dict(spread_usd_per_oz=spread, max_abs_h1_move_20=round(max(changes), 4),
                   issues=issues, execution_allowed=False)
    summary = f"สเปรด {spread:.2f} USD/oz · การเปลี่ยนแปลงราคาปิด H1 สูงสุด 20 ช่วง {max(changes):.2f} USD/oz"
    if issues:
        summary += " · ต้องตรวจข้อมูล " + ", ".join(issues)
    return report("MT5 Demo + agent status", summary, metrics, "REVIEW" if issues else "OK")


def manager(reports):
    issues = [name for name, r in reports.items() if r["status"] != "OK"]
    lines = []
    if not any(k in issues for k in ("technical", "bull", "bear")):
        deviations = []
        for frame, metrics in reports["technical"]["evidence"].items():
            up = reports["bull"]["evidence"][frame]["support"]
            down = reports["bear"]["evidence"][frame]["support"]
            movement = metrics["close"] - metrics["sma20"]
            deviations.append(movement)
            relation = "สวนทางกัน" if movement * (up - down) < 0 else "สอดคล้องกัน"
            if movement == 0 or up == down:
                relation = "ยังแยกทิศทางไม่ได้"
            lines.append(f"{frame} ราคาปิดเทียบ SMA20 และโครงสร้างราคา{relation} "
                         f"(ส่วนต่าง {movement:+.3f}, คู่ขึ้น/ลง {up}/{down})")
        if min(deviations) < 0 < max(deviations):
            lines.append("กรอบเวลาให้ภาพต่างกัน ราคาปิดอยู่เหนือค่าเฉลี่ยในบางกรอบและต่ำกว่าในบางกรอบ")
        if "news" not in issues:
            tone = sum(h["tone"] for h in reports["news"]["evidence"])
            if tone and any(d * tone < 0 for d in deviations):
                lines.append("ทิศทางคำในหัวข่าวส่วนใหญ่ที่จำแนกได้สวนทางกับราคาเทียบ SMA20 บางกรอบ")
    if issues:
        lines.append("ข้อมูลที่ต้องตรวจเพิ่ม " + ", ".join(issues))
    for name, result in reports.items():
        if name not in ("technical", "bull", "bear"):
            lines.append(result["summary"])
    return report("LangGraph", "\n".join(lines), {"inputs": sorted(reports), "issues": issues},
                  "REVIEW" if issues else "OK")
