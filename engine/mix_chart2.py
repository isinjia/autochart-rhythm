"""혼합 채보: 규칙 채보(최신 채보, MF)를 바탕으로, 공개 채보로 학습한 모델은 확신할 때만 고친다.

- 지우기: 규칙 노트 주변 ±150ms 에 모델 후보가 전혀 없으면(확률 0.1 미만) 지운다. 단 규칙 채보의 마지막 3초(곡 끝 마무리)는 지우지 않는다.
- 옮기기: 규칙 노트를 모델이 약하게 보고(0.3 미만) 바로 옆 칸(60~150ms)에 모델이 아주 확신(0.9 이상)하는 소리가 있고
  그 자리에 다른 노트가 없으면 그 소리로 옮긴다(레인은 그대로).
- 더하기: 규칙 채보가 0.3초 넘게 비어 있는 곳에서 모델이 아주 확신(0.9 이상)하는 소리를 더한다.
  레인은 공개 주선율 모델(melody2)로 잰 음 높이가 앞 노트보다 높으면 오른쪽, 낮으면 왼쪽.
- 옮기거나 더한 노트는 박자의 16분 칸에 50ms 안이면 맞춘다. 두 엄지 규칙을 어기는 새 노트는 뺀다.
사용: python mix_chart.py 곡 후보확률.json out.json
"""
import json, sys
import numpy as np, librosa
from thumbify import check

song, cand, out = sys.argv[1:4]
base = [[n["t"], n["lane"], n["len"]] for n in json.load(open(f"out/{song}.MF.json"))["notes"]]
c = np.array(json.load(open(cand))[song]); ct, cp = c[:, 0], c[:, 1]
A = json.load(open(f"out/{song}.analysis.json")); b = np.array(A["beats"])
grid = np.concatenate([np.linspace(b[i], b[i + 1], 5)[:-1] for i in range(len(b) - 1)] + [b[-1:]])
snap = lambda t: float(grid[np.abs(grid - t).argmin()]) if np.abs(grid - t).min() <= 0.05 else float(t)
import os
if os.path.exists(f"out/sal/{song}.melody2.npz"):
    d = np.load(f"out/sal/{song}.melody2.npz"); S = d["S"].astype(np.float32) / 255; times = d["times"]; midi = librosa.hz_to_midi(d["freqs"])
    def pitch(t):
        i0, i1 = np.searchsorted(times, [t, t + 0.12]); s = S[:, i0:max(i1, i0 + 1)].mean(1); return float(midi[s.argmax()])
else:   # 주선율 살리언스가 없으면 규칙 채보가 고른 주인공 선율(melody)의 가장 가까운 음 높이
    _M = json.load(open(f"out/{song}.MF.json"))["melody"]; _mt = np.array([m["t"] for m in _M]); _mp = np.array([m.get("pitch", 60) for m in _M])
    def pitch(t): return float(_mp[np.abs(_mt - t).argmin()])
sup = lambda t, w=0.06: float(cp[np.abs(ct - t) <= w].max()) if (np.abs(ct - t) <= w).any() else 0.0

notes, log = [], {"지움": [], "옮김": [], "더함": []}
for n in base:
    s = sup(n[0])
    # 지우기는 엄격하게: ±150ms 안에 모델 후보(0.1 이상)가 하나도 없을 때만. 소리는 있는데 시각만 조금 어긋난 노트는 지우지 않는다
    # (사용자: 북극성 40초까지 지운 게 더 별로, Edgar 끝에서 뺀 건 별로). 곡 끝 마무리 노트(마지막 3초)는 지우지 않는다.
    if sup(n[0], 0.15) < 0.1 and n[0] < base[-1][0] - 3: log["지움"].append(round(n[0], 2)); continue
    if s < 0.3 and n[0] < base[-1][0] - 3:     # 끝 마무리는 옮기지도 않는다
        k = np.where((np.abs(ct - n[0]) > 0.06) & (np.abs(ct - n[0]) <= 0.15) & (cp >= 0.9))[0]
        k = [j for j in k if min(abs(m[0] - ct[j]) for m in base + notes) > 0.06]
        if k:
            j = max(k, key=lambda j: cp[j]); t = snap(ct[j])
            if sum(check(sorted(notes + [[t, n[1], n[2]]])).values()) <= sum(check(sorted(notes + [n])).values()):
                log["옮김"].append((round(n[0], 2), round(t, 2))); notes.append([t, n[1], n[2]]); continue
    notes.append(n)
bt = np.array([n[0] for n in base])
for t, p in zip(ct, cp):
    if p < 0.9 or np.abs(bt - t).min() <= 0.3: continue
    t = snap(t); prev = max((n for n in notes if n[0] < t - 0.01), key=lambda n: n[0], default=None)
    lane = 1
    if prev:
        up = pitch(t) >= pitch(prev[0]); lane = min(3, prev[1] + 1) if up else max(0, prev[1] - 1)
        if lane == prev[1]: lane = 2 if prev[1] < 2 else 1
    trial = sorted(notes + [[t, lane, 0]])
    if sum(check(trial).values()) <= sum(check(notes).values()): notes = trial; log["더함"].append(round(t, 2))
notes = sorted(notes)
for i in range(len(notes) - 1):
    if notes[i][2] and notes[i][0] + notes[i][2] > notes[i + 1][0] - 0.15: notes[i][2] = 0
json.dump({"method": "mix", "notes": [{"t": n[0], "lane": n[1], "len": n[2]} for n in notes], "log": log}, open(out, "w"), ensure_ascii=False)
print(song, "규칙", len(base), "→ 혼합", len(notes), {k: len(v) for k, v in log.items()}, "두 엄지", check(notes))
for k, v in log.items(): print("  ", k, v[:40])
