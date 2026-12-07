"""난이도별 채보: 노멀 = 지금 혼합 채보(MX). 이지는 노멀에서 덜고, 하드·베리하드는 노멀 위에 실제 어택만 얹는다.
- 박자 격자(16분 칸) 위에서 칸마다 실제 소리(피아노 양손 타건, 킥·스네어, 학습 모델 확률)를 잰다.
- 이지: 8분 자리 노트는 모두 남기고, 16분 자리 노트는 앞뒤 16분 칸이 비어 있을 때(당김음)만 남긴다. 빠른 채움음만 빠진다.
- 하드: 비어 있는 8분 자리 중 실제 어택(피아노·스네어·킥)이 뚜렷한 곳을 더한다.
- 베리하드: 하드 + 비어 있는 16분 자리의 피아노 타건(달리기·꾸밈음) + 강박의 동시치기(킥과 피아노 양손이 함께 칠 때).
사용: python tiers.py 곡 피아노채보.json 모델확률.json  → out/곡.tiers.json
"""
import json, sys
import numpy as np
from thumbify import check

song, pfile, cfile = sys.argv[1:4]
A = json.load(open(f"out/{song}.analysis.json")); b = np.array(A["beats"])
import os
if np.median(np.diff(b)) < 0.45: b = b[::2]   # 빠른 곡(140BPM 넘게 잡힌 곡)은 반 박자 격자: 16분 칸이 32분이 되지 않게
CAP_H, CAP_V = float(os.environ.get("CAP_H", 0.3)), float(os.environ.get("CAP_V", 0.7))
NPS_H, NPS_V = float(os.environ.get("NPS_H", 0)), float(os.environ.get("NPS_V", 0))   # 빠른 곡 시험용: 하드·베리하드 목표 밀도(초당) — 실제 어택이 있는 자리만
P = np.array(json.load(open(pfile))["notes"])           # [onset, offset, pitch, vel]
C = np.array(json.load(open(cfile))[song]); ct, cp = C[:, 0], C[:, 1]
N = [[n["t"], n["lane"], n["len"]] for n in json.load(open(f"out/{song}.{os.environ.get('NORM', 'MX')}.json"))["notes"]]
g = np.concatenate([np.linspace(b[i], b[i + 1], 5)[:-1] for i in range(len(b) - 1)] + [b[-1:]])
q = np.arange(len(g)) % 4

def med_off(x):
    d = np.array([g[np.abs(g - t).argmin()] - t for t in x]); d = d[np.abs(d) < 0.06]; return float(np.median(d))
oN, oP = med_off([n[0] for n in N]), med_off(P[:, 0])
H = {k: np.array(A["stems"]["drums"]["hits"][k]) for k in ("kick", "snare")}
oH = {k: med_off(H[k][:, 0]) for k in H}
W = 0.045
def at(times, off, k): return np.abs(times + off - g[k]) <= W
slot = {}
for k in range(len(g)):
    pm = at(P[:, 0], oP, k)
    slot[k] = dict(pitch=P[pm, 2].astype(int).tolist(), vel=float(P[pm, 3].max()) if pm.any() else 0.0,
                   kick=float(H["kick"][at(H["kick"][:, 0], oH["kick"], k), 1].max(initial=0)),
                   snare=float(H["snare"][at(H["snare"][:, 0], oH["snare"], k), 1].max(initial=0)),
                   model=float(cp[np.abs(ct - (g[k] - oN)) <= 0.05].max(initial=0)))
T = lambda k: round(float(g[k] - oN), 4)              # 노멀 채보와 같은 시간축
def kof(t):
    k = int(np.abs(g - (t + oN)).argmin()); return k if abs(g[k] - (t + oN)) <= W else None
occ = {}
for i, n in enumerate(N):
    k = kof(n[0])
    if k is not None: occ.setdefault(k, i)
held = [(n[0], n[0] + n[2], n[1]) for n in N if n[2] > 0]
in_hold = lambda t: any(a - 0.05 <= t <= e + 0.05 for a, e, l in held)
top = lambda k: max(slot[k]["pitch"]) if slot[k]["pitch"] else None
end = N[-1][0]

def easy():
    keep = []
    for n in N:
        k = kof(n[0])
        if k is None or q[k] in (0, 2) or n[2] > 0: keep.append(n); continue
        if (k - 1) not in occ and (k + 1) not in occ: keep.append(n)   # 당김음은 남김
    if len(keep) > 0.8 * len(N):   # 16분이 거의 없는 곡: 박 사이 8분 노트를 앞뒤 박이 모두 찼을 때만 덜어냄(박 위 리듬은 그대로)
        ok = {kof(n[0]) for n in keep}; k2 = []
        for n in keep:
            k = kof(n[0])
            if k is not None and q[k] == 2 and n[2] == 0 and (k - 2) in ok and (k + 2) in ok and len(keep) - (len(keep) - len(k2)) >= 0:
                pass
            else:
                k2.append(n)
        keep = k2 if len(k2) >= 0.55 * len(N) else keep
    return keep

def score(k):
    s = slot[k]; return s["vel"] + 0.5 * min(1, s["snare"]) + 0.3 * min(1, s["kick"]) + 0.3 * (s["model"] >= 0.5)

def adds(qs, need_piano):
    out = []
    for k in range(len(g)):
        if k in occ or q[k] not in qs or g[k] - oN > end or g[k] - oN < N[0][0]: continue
        s = slot[k]
        if in_hold(T(k)): continue
        if need_piano and s["vel"] < 0.45: continue
        if not need_piano and s["vel"] < 0.45 and s["snare"] < 0.6 and s["kick"] < 0.8: continue
        out.append((score(k), k))
    return out

HAND = lambda l: 0 if l < 2 else 1
def place(base, newk, chords):
    """base: 고정 노트, newk: 더할 칸(단일), chords: 동시치기를 더할 칸. 레인은 음 높이 방향 + 손 번갈기 + 같은 칸 연타 피하기."""
    ev = [dict(t=n[0], lane=n[1], len=n[2], fixed=True, k=kof(n[0])) for n in base]
    ev += [dict(t=T(k), lane=None, len=0, fixed=False, k=k) for k in newk]
    ev.sort(key=lambda e: e["t"])
    pitch = lambda e: top(e["k"]) if e["k"] is not None else None
    for i, e in enumerate(ev):
        if e["fixed"]: continue
        pv = ev[i - 1] if i else None
        nx = next((x for x in ev[i + 1:] if x["lane"] is not None), None)
        best = None
        for l in range(4):
            c = 0.0
            if pv:
                gap = e["t"] - pv["t"]
                if l == pv["lane"]: c += 3 if gap < 0.3 else 0.5
                if HAND(l) == HAND(pv["lane"]) and gap < 0.2: c += 1.5
                p0, p1 = pitch(pv), pitch(e)
                if p0 is not None and p1 is not None and p1 != p0:
                    if (p1 > p0) != (l > pv["lane"]): c += 1
            if nx:
                gap = nx["t"] - e["t"]
                if l == nx["lane"]: c += 3 if gap < 0.3 else 0.5
                if HAND(l) == HAND(nx["lane"]) and gap < 0.2: c += 1.5
            c += 0.01 * abs(l - 1.5)
            if best is None or c < best[0]: best = (c, l)
        e["lane"] = best[1]
    notes = [[e["t"], e["lane"], e["len"]] for e in ev]
    for k in chords:
        t = T(k); i = min(range(len(notes)), key=lambda j: abs(notes[j][0] - t))
        if abs(notes[i][0] - t) > 0.03: continue
        L = notes[i][1]; prev = [n for n in notes if t - 0.3 < n[0] < t - 0.01]; nxt = [n for n in notes if t + 0.01 < n[0] < t + 0.3]
        opts = [l for l in range(4) if HAND(l) != HAND(L)]
        opts.sort(key=lambda l: sum(1 for n in prev + nxt if n[1] == l))
        notes.append([t, opts[0], 0])
    return sorted(notes, key=lambda n: (n[0], n[1]))

E = easy()
db = np.array(A["downbeats"])
isdown = lambda k: q[k] == 0 and np.abs(db - g[k]).min() < 0.05
both = lambda k: len(slot[k]["pitch"]) >= 2 and max(slot[k]["pitch"]) - min(slot[k]["pitch"]) >= 7
def chords_where(cond, ks):
    r = [k for k in sorted(set(ks)) if cond(k) and both(k) and not in_hold(T(k) + 0.06) and not in_hold(T(k) - 0.06)]
    lim = int(0.25 * len(N))   # 동시치기는 노멀 노트 수의 25%까지(센 것부터): 화음 많은 느린 곡이 동시치기 투성이가 되지 않게
    return sorted(sorted(r, key=lambda k: -(slot[k]["vel"] + slot[k]["kick"]))[:lim])
c8, c16 = adds((0, 2), False), adds((1, 3), True)
def cap(lst, n):
    lst = sorted(lst, reverse=True)[:max(0, int(n))]; return [k for s, k in lst]
hard_k = cap([x for x in c8 if x[0] >= 0.5] + [x for x in c16 if x[0] >= 1.1], max(CAP_H * len(N) * 0.85, NPS_H * A["duration"] - len(N)))
Hd = place(N, hard_k, chords_where(lambda k: isdown(k) and slot[k]["kick"] >= 0.3, list(occ) + hard_k))
vh_k = cap([x for x in c8 if x[0] >= 0.5] + [x for x in c16 if x[0] >= 0.5], max(CAP_V * len(N) * 0.75, NPS_V * A["duration"] - len(N)))
VH = place(N, vh_k, chords_where(lambda k: (q[k] == 0 and slot[k]["kick"] >= 0.3) or (q[k] in (0, 2) and len(slot[k]["pitch"]) >= 3 and slot[k]["vel"] >= 0.65), list(occ) + vh_k))
dur = A["duration"]
res = {"EZ": E, "NM": N, "HD": Hd, "VH": VH}
for k, v in res.items():
    t = np.array([n[0] for n in v])
    print(k, len(v), "nps", round(len(v) / dur, 2), "max/5s", max(int(((t >= a) & (t < a + 5)).sum()) for a in np.arange(0, dur, 5)),
          "chords", int((np.diff(t) < 0.01).sum()), check(v))
print("offsets ms", round(oN * 1000, 1), round(oP * 1000, 1), {k: round(v * 1000, 1) for k, v in oH.items()})
json.dump({k: [[round(n[0], 4), n[1], n[2]] for n in v] for k, v in res.items()}, open(f"out/{song}.tiers.json", "w"))
if len(sys.argv) > 4:
    for nm, c in (("8th", adds((0, 2), False)), ("16th", adds((1, 3), True))):
        s = np.array([x[0] for x in c]); print(nm, len(s), [int((s >= th).sum()) for th in (0.5, 0.7, 0.9, 1.1)])
    print("empty 8th slots in song range", sum(1 for k in range(len(g)) if k not in occ and q[k] in (0, 2) and N[0][0] < g[k] - oN < end))
