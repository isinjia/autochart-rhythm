"""피아노가 없는 곡용: 가장 크게 들리는 선율 악기(other 스템)가 '실제로 소리를 내는 순간'마다 노트 하나.
- 노트 시각 = other 스템의 어택(스펙트럼 플럭스 온셋). 격자에 억지로 맞추지 않는다.
- 레인 = 그 순간 시작한 음들 중 윗줄 음(없으면 길게 끄는 선율 스템의 음, 그것도 없으면 앞 음).
- 리프가 2.5초 넘게 쉬는 곳은 길게 끄는 선율(보컬 스템, melody_mono)의 '음이 바뀌는 순간'으로 채운다.
- 시간 보정: 스템 지연 25ms + 플럭스 지연 32ms.

사용: python melody_riff.py out/X.analysis.json out/X.vox.json out/X.MF.json [박간격 첫박시각 [레인용 최저음]]
(끄는 선율이 없는 곡은 vox 자리에 빈 목록 파일)
"""
import json, sys
import numpy as np
from melody_easy import lanes
from thumbify import thumbify, check

STEM_DELAY, FLUX_LAG = 0.02506, 0.039   # 플럭스 지연은 Login 기준 채보와 같은 잣대(스템 어택 대비)로 맞춘 값
MIN_STR = 0.5      # 이보다 약한 어택은 뺀다
MIN_GAP = 0.14     # 이보다 붙은 어택은 센 쪽만
REST = 2.5         # 리프가 이만큼 쉬면 끄는 선율로 채운다
HOLD_MIN = 0.7


def riff(A, V, stem="other", grid=None, min_pitch=0):
    """grid=(박 간격, 첫 박 시각[원곡 시간축]): 기계처럼 일정한 곡은 어택을 16분 격자에 붙이고(±45ms), 격자에서 벗어난 어택은 뺀다."""
    st = A["stems"][stem]
    N = sorted(n for n in st["notes"] if n[3] > 0.2 and n[2] >= min_pitch)
    ons = sorted((o[0] - FLUX_LAG, o[1]) for o in st["onsets"] if o[1] >= MIN_STR and o[0] < A.get("music_end", A["duration"]))
    raw = ons
    if grid:
        P, ph = grid; S = P / 4; snapped = {}
        off = [((t - STEM_DELAY - ph + S / 2) % S - S / 2) for t, s in ons]
        med = float(np.median(off))            # 느린 어택 때문에 생기는 전체 치우침
        for (t, s), o in zip(ons, off):
            if abs(o - med) > 0.045: continue
            k = round((t - STEM_DELAY - o - ph) / S)
            if k not in snapped or s > snapped[k][1]: snapped[k] = (ph + k * S + STEM_DELAY, s, t)
        ons = [(v[0], v[1]) for k, v in sorted(snapped.items())]
        raw = [(v[2], v[1]) for k, v in sorted(snapped.items())]
        print("격자 맞춤: 어택", len(off), "남김", len(ons), "치우침(ms)", round(med * 1000, 1))
    keep = []
    for (t, s), (rt, _) in zip(ons, raw):
        if keep and t - keep[-1][0] < (0.1 if grid else MIN_GAP):
            if s > keep[-1][1]: keep[-1] = (t, s, rt)
            continue
        keep.append((t, s, rt))

    def vox_pitch(t):
        for n in V:
            if n["t"] - 0.05 <= t < n["end"] + 0.05: return n["pitch"]
        return None

    out, prev = [], None
    for t, s, rt in keep:
        g = [n for n in N if abs(n[0] - rt) <= 0.07]
        if g:
            amax = max(n[3] for n in g)
            top = max((n for n in g if n[3] >= 0.6 * amax), key=lambda n: n[2])
            pitch, end, src = top[2], top[1], "riff"
        else:
            pitch, end, src = vox_pitch(t) or prev or 69, t + 0.2, "riff-nopitch"
        out.append(dict(t=t, end=max(end, t + 0.1), pitch=int(pitch), amp=float(min(1.0, s)), how=src))
        prev = pitch
    return out


def fill_rests(ms, V, dur):
    """리프가 쉬는 곳: 끄는 선율의 음이 바뀌는 순간을 노트로 (같은 음이 이어지는 조각은 한 음으로 합침)."""
    line = []
    for n in V:
        if line and n["pitch"] == line[-1]["pitch"] and n["t"] - line[-1]["end"] < 0.25:
            line[-1]["end"] = n["end"]; continue
        line.append(dict(t=n["t"], end=n["end"], pitch=n["pitch"], amp=min(1.0, n["amp"]), how="line"))
    line = [n for n in line if n["end"] - n["t"] >= 0.15]
    ts = [m["t"] for m in ms]
    gaps = [(a, b) for a, b in zip([0.0] + ts, ts + [dur]) if b - a >= REST]
    add = [n for n in line if any(a + 0.5 <= n["t"] <= b - 0.5 for a, b in gaps)]
    return sorted(ms + add, key=lambda m: m["t"]), gaps, len(add)


def to_notes(ms, dur):
    ls = lanes(ms)
    for i in range(1, len(ms)):
        if ms[i]["t"] - ms[i - 1]["t"] < 0.28 and (ls[i] < 2) == (ls[i - 1] < 2):
            up = ms[i]["pitch"] >= ms[i - 1]["pitch"]
            ls[i] = (2 if up else 1) if ls[i - 1] < 2 else (1 if not up else 2)
            if ls[i - 1] >= 2 and up: ls[i] = 1
    notes = []
    for i, (m, l) in enumerate(zip(ms, ls)):
        nxt = ms[i + 1]["t"] if i + 1 < len(ms) else dur
        d = min(m["end"], nxt - 0.2) - m["t"]
        notes.append([round(m["t"], 4), l, round(d, 3) if d >= HOLD_MIN else 0])
    return [[round(n[0] - STEM_DELAY, 4), n[1], n[2]] for n in thumbify(notes)]


if __name__ == "__main__":
    A = json.load(open(sys.argv[1])); V = json.load(open(sys.argv[2]))
    dur = A.get("music_end", A["duration"])
    grid = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else None
    ms = riff(A, V, grid=grid, min_pitch=int(sys.argv[6]) if len(sys.argv) > 6 else 0)
    n0 = len(ms)
    ms, gaps, added = fill_rests(ms, V, dur) if V else (ms, [], 0)
    notes = to_notes(ms, dur)
    json.dump({"method": "riff", "notes": [{"t": n[0], "lane": n[1], "len": n[2]} for n in notes], "melody": ms}, open(sys.argv[3], "w"))
    t = np.array([n[0] for n in notes])
    print("riff", n0, "fill", added, "gaps", [(round(a, 1), round(b, 1)) for a, b in gaps])
    print("notes", len(notes), "holds", sum(1 for n in notes if n[2]), "nps", round(len(notes) / dur, 2), "per 10s", [int(((t >= a) & (t < a + 10)).sum()) for a in range(0, 120, 10)])
    print("min gap", round(float(np.diff(t).min()), 3), "thumb check", check(notes))
