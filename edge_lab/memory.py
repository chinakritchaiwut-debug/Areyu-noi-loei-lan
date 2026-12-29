"""Append-only research index and preflight, from work/TradingAgents."""
import csv, json, re, argparse, hashlib
from pathlib import Path
from .data import OUT, sha

LOG=OUT/"EXPERIMENT_LOG.csv"
COLUMNS=["id","kind","status","hypothesis","parameters","data_version","result","source","fingerprint"]

def fingerprint(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()

def previous():
    if not LOG.exists():
        return []
    with LOG.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def add(rows):
    old={r["id"]:r for r in previous()}
    pending=[]
    for row in rows:
        row["fingerprint"]=fingerprint(row["parameters"]+" "+row["data_version"])
        if row["id"] in old:
            if old[row["id"]]!=row:
                raise ValueError("Existing entry differs, version separately: "+row["id"])
        else:
            pending.append(row)
    if not pending:
        return
    with LOG.open("a",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=COLUMNS)
        if not old:
            w.writeheader()
        w.writerows(pending)

def rows():
    # Use original result files, never assign a modern raw-data hash retrospectively.
    for p in sorted(OUT.parent.glob("*/*.csv")):
        if p.parent==OUT or any(t in p.stem for t in ("trades","daily","calendar")):
            continue
        with p.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            for i,d in enumerate(reader,1):
                src="../"+p.parent.name+"/"+p.name
                yield dict(id=f"archive/{src[3:]}#{i}",kind="legacy_result",status="archived",
                    hypothesis=p.parent.name,parameters=json.dumps(dict(list(d.items())[:5]),ensure_ascii=False),
                    data_version="raw version unknown",result=json.dumps(d,ensure_ascii=False),source=src)
    text=(OUT/"journal.md").read_text(encoding="utf-8")
    for item in re.split(r"(?m)^## (?=\d{3})",text)[1:]:
        name=item.split()[0]
        if "### Result " not in item:
            continue
        main,result=item.split("### Result ",1)
        files=sorted(OUT.glob(name+"*.csv")) if len(name)==3 else []
        if name.startswith("023"):
            files=[OUT/name/"lock.json"]
        elif (OUT/name/"lock.json").exists():
            files.append(OUT/name/"lock.json")
        pin=";".join(p.name+"="+sha(p) for p in files)
        yield dict(id=name,kind="journal",status=result.splitlines()[0],hypothesis=main.splitlines()[0],
            parameters=main.strip(),data_version=("artifact hashes only " if not name.startswith("023") else "lock ")+pin,
            result=result.strip(),source="journal.md")
    version=sha(OUT/"023b"/"lock.json")
    for group in ("pooled","annual","conditional"):
        p=OUT/"023b"/(group+".csv")
        with p.open(newline="") as f:
            for i,d in enumerate(csv.DictReader(f),1):
                yield dict(id=f"023b/{group}/{i}",kind=group,status="development only",
                    hypothesis=d["family"],parameters=json.dumps({k:v for k,v in d.items()
                    if k in ("feed","scale","family","minutes","fold","regime","session","direction")}),
                    data_version=version,result=json.dumps(d),source="023b/"+p.name)

def register(name,protocol):
    spec=json.loads(Path(protocol).read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9]{3}[a-z]?",name)
    for field in ("hypothesis","parameters","data_version","assumptions","prior_review","change"):
        if not spec.get(field):
            raise ValueError(field)
    params=json.dumps(spec["parameters"],sort_keys=True,ensure_ascii=False)
    key=fingerprint(params+" "+spec["data_version"])
    prior=previous()
    if any(r["fingerprint"]==key or r["id"]==name for r in prior):
        raise ValueError("Duplicate protocol or ID. Review existing results.")
    check(spec["hypothesis"])
    dest=OUT/name
    dest.mkdir(exist_ok=False)
    (dest/"lock.json").write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding="utf-8")
    add([dict(id=name+"/plan",kind="protocol",status="registered",hypothesis=spec["hypothesis"],
              parameters=params,data_version=spec["data_version"],result="pending",source=name+"/lock.json")])

def check(query):
    terms=set(re.findall(r"[\w]+",query.lower()))
    if not terms:
        raise ValueError("Specify a family, rule and horizon")
    seen=previous()
    ranked=[]
    for r in seen:
        corpus=" ".join(r[k] for k in ("hypothesis","parameters","result"))
        overlap=terms.intersection(re.findall(r"[\w]+",corpus.lower()))
        if overlap:
            ranked.append((len(overlap),r["id"],r["source"]))
    print("Review history and registry before registration. Similar entries:",len(ranked))
    print(sorted(ranked,reverse=True)[:15])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--index",action="store_true")
    parser.add_argument("--check")
    parser.add_argument("--register",nargs=2,metavar=("ID","PLAN_JSON"))
    args=parser.parse_args()
    if args.index:
        add(list(rows()))
        print(len(previous()),"indexed records")
    if args.check:
        check(args.check)
    if args.register:
        register(*args.register)
