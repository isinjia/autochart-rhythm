"""라스트오리진 곡 규칙 채보(지금 방식 일반화).
- 연주곡(inst): 구간마다 가장 크게 들리는 선율 스템(piano/guitar/other)의 어택마다 노트(melody_riff 방식).
- 보컬곡(vocal): 보컬 스템의 음 바뀜·다시 부름(melody_mono). 보컬이 2.5초 넘게 쉬는 곳은 연주곡 방식으로 채움.
사용: python lo_chart.py 곡ID inst|vocal out/곡.MF.json
"""
import sys, json, os
import numpy as np, librosa
import analyze, melody_riff
from melody_riff import riff, to_notes
from melody_mono import mono_notes
from thumbify import check

sid, mode, out = sys.argv[1:4]
if len(sys.argv) > 4: melody_riff.MIN_STR = float(sys.argv[4])
A = json.load(open(f"out/{sid}.analysis.json"))
sd = f"stems/htdemucs_6s/{sid}"
dur = A["duration"]
cache = f"out/{sid}.extra_stems.json"
if os.path.exists(cache):
    A["stems"].update(json.load(open(cache)))
else:
    ex = {}
    for st in ["piano", "guitar"]:
        y, _ = librosa.load(f"{sd}/{st}.wav", sr=analyze.SR, mono=True)
        rms, ons = analyze.stem_feats(y)
        ex[st] = {"onsets": ons, "rms": np.round(rms, 5).tolist(), "notes": analyze.notes_of(f"{sd}/{st}.wav")}
    json.dump(ex, open(cache, "w")); A["stems"].update(ex)
hop = A["rms_hop"]
MEL = ["piano", "guitar", "other"]
rms = {s: np.array(A["stems"][s]["rms"]) for s in MEL}
R = {s: riff(A, [], stem=s) for s in MEL}

def inst_between(a, b):
    """a~b 구간: 구간(analysis sections)마다 가장 큰 선율 스템의 리프 노트."""
    res = []
    for sec in A["sections"]:
        s0, s1 = max(a, sec["start"]), min(b, sec["end"])
        if s1 - s0 <= 0: continue
        i0, i1 = int(s0 / hop), max(int(s1 / hop), int(s0 / hop) + 1)
        st = max(MEL, key=lambda s: rms[s][i0:i1].mean() if i0 < len(rms[s]) else 0)
        res += [dict(m, src=st) for m in R[st] if s0 <= m["t"] < s1]
    # 첫 구간 앞
    if A["sections"] and a < A["sections"][0]["start"]:
        st = "other"; res += [dict(m, src=st) for m in R[st] if a <= m["t"] < min(b, A["sections"][0]["start"])]
    return res

if mode == "inst":
    ms = inst_between(0, dur)
else:
    V = mono_notes(f"{sd}/vocals.wav")
    V = [n for n in V if n["end"] - n["t"] >= 0.09]
    vs = []
    for n in V:
        if vs and n["t"] - vs[-1]["t"] < melody_riff.MIN_GAP:
            continue
        vs.append(dict(t=n["t"], end=n["end"], pitch=n["pitch"], amp=min(1.0, n["amp"]), how="vocal", src="vocals"))
    ts = [m["t"] for m in vs]
    gaps = [(x, y) for x, y in zip([0.0] + [m["end"] for m in vs], ts + [dur]) if y - x >= melody_riff.REST]
    fill = []
    for x, y in gaps:
        fill += [m for m in inst_between(x + 0.25, y - 0.25)]
    ms = sorted(vs + fill, key=lambda m: m["t"])
    print("vocal", len(vs), "fill", len(fill), "gaps", [(round(x, 1), round(y, 1)) for x, y in gaps])
ms.sort(key=lambda m: m["t"])
keep = []
for m in ms:
    if keep and m["t"] - keep[-1]["t"] < melody_riff.MIN_GAP:
        if m["amp"] > keep[-1]["amp"]: keep[-1] = m
        continue
    keep.append(m)
notes = to_notes(keep, dur)
json.dump({"method": "lo-" + mode, "notes": [{"t": n[0], "lane": n[1], "len": n[2]} for n in notes],
           "melody": keep}, open(out, "w"))
t = np.array([n[0] for n in notes])
from collections import Counter
print(sid, "notes", len(notes), "nps", round(len(notes) / dur, 2), "holds", sum(1 for n in notes if n[2]),
      "src", Counter(m["src"] for m in keep), "per20s", [int(((t >= a) & (t < a + 20)).sum()) for a in range(0, int(dur), 20)], "check", check(notes))
