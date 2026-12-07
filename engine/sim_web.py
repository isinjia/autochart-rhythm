"""채보 비교 페이지(시뮬레이터) 자료 갱신: 소울워커 4곡 추가 + 모든 곡에 새 이지·하드·베리하드(노멀 기준) 넣기."""
import json, sys
from thumbify import thumbify
src, out = sys.argv[1:3]
D = json.load(open(src))
NEW = [("SW_LeeNaBi", "SoulWorker · LeeNaBi Theme"), ("SW_Area9", "SoulWorker · AREA 9"), ("SW_Boss1", "SoulWorker · Boss Theme No.1"), ("SW_Dipluce", "SoulWorker · Dipluce Horizon"), ("FAST_District6", "빠른 곡 · SoulWorker District6 레이드 보스"), ("FAST_Promises", "빠른 곡 · R2Beat PROMISES")]
have = {s["id"] for s in D["songs"]}
for sid, title in NEW:
    if sid in have: continue
    A = json.load(open(f"out/{sid}.analysis.json")); M = json.load(open(f"out/{sid}.MX.json")); F = json.load(open(f"out/{sid}.MF.json"))
    mf = [[n["t"], n["lane"], n["len"]] for n in F["notes"]]; mx = [[n["t"], n["lane"], n["len"]] for n in M["notes"]]
    secs = [dict(start=x["start"], end=x["end"], label=x["label"], lead="inst") for x in A["sections"]]
    L = M["log"]; mft = set(round(n[0], 4) for n in mf); mxt = set(round(n[0], 4) for n in mx)
    new = [n[0] for n in mx if round(n[0], 4) not in mft]; movT = [b for a, b in L["옮김"]]; sr = [a for a, b in L["옮김"]]
    mov = [t for t in new if any(abs(t - b) < 0.006 for b in movT)]; add = [t for t in new if t not in mov]
    mfm = thumbify(mf); dl = lambda ns: [[n[0], n[1]] for n in ns if round(n[0], 4) not in mxt and not any(abs(n[0] - a) < 0.006 for a in sr)]
    b = A["beats"]; bpm = 60 / ((b[-1] - b[0]) / (len(b) - 1))
    D["songs"].append(dict(id=sid, title=title, file=f"{sid}.mp3", duration=round(A["duration"], 2), bpm=round(bpm, 1), pianoFile=None, sections=secs,
                           preview=secs[1]["start"] if len(secs) > 1 else 0, charts={"MF": mf, "MF-m": mfm, "MX": mx, "MX-m": thumbify(mx)}, blind=[],
                           mx={"add": add, "mov": mov, "del": dl(mf), "delm": dl(mfm)}))
for s in D["songs"]:
    try: T = json.load(open(f"out/{s['id']}.tiers.json"))
    except FileNotFoundError: continue
    for k in ("EZ", "HD", "VH"):
        s["charts"][k] = T[k]; s["charts"][k + "-m"] = thumbify([list(n) for n in T[k]])
    if s["id"] == "Login": s["title"] = "SoulWorker · 메인 테마 (Login)"
    print(s["id"], {k: len(s["charts"][k]) for k in ("EZ", "HD", "VH")}, "노멀", len(s["charts"].get("ZX") or s["charts"]["MX"]))
json.dump(D, open(out, "w"), ensure_ascii=False, separators=(",", ":"))
