"""피아노 전사가 없는 곡용: 규칙 채보가 쓴 주인공 스템(10% 이상)들의 음 시작을 tiers.py 의 '피아노 타건' 자리에 넣는다.
세기는 스템 안 순위로 바꿈(중앙값 = 0.45, 상위 25% = 0.65) → Login 피아노 전사 문턱과 같은 뜻(위 절반만 '뚜렷한 어택').
사용: python lead_attacks.py 곡 → out/곡.leadatk.json"""
import json, sys
import numpy as np
from collections import Counter
s = sys.argv[1]
A = json.load(open(f"out/{s}.analysis.json")); E = json.load(open(f"out/{s}.extra_stems.json"))
src = Counter(m["src"] for m in json.load(open(f"out/{s}.MF.json"))["melody"]); tot = sum(src.values())
use = [k for k, v in src.items() if v / tot >= 0.1]
if "vocals" in use:   # 보컬곡: 하드 이상에서 얹을 어택은 반주 중 가장 큰 선율 악기에서도 받는다
    rm = {st: float(np.mean((A["stems"].get(st) or E[st])["rms"])) for st in ("piano", "guitar", "other")}
    inst = max(rm, key=rm.get)
    if inst not in use: use.append(inst)
out = []
for st in use:
    n = np.array((A["stems"].get(st) or E[st])["notes"]); v = n[:, 3]
    r = v.argsort().argsort() / max(1, len(v) - 1)
    n[:, 3] = np.clip(0.45 + (r - 0.5) * 0.8, 0, 1); out += n.tolist()
out.sort()
json.dump({"notes": out, "stems": use}, open(f"out/{s}.leadatk.json", "w"))
print(s, use, len(out))
