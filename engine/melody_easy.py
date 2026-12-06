"""쉬운 '주인공 소리만' 채보: 피아노 주선율 음 하나 = 노트 하나.
- 반주·드럼·채움 노트·동시치기 없음.
- 타이밍은 격자에 억지로 맞추지 않고 실제 음 시작(스템 온셋)에 맞춘다.
- 주선율 음은 솎아내지 않는다 (빠른 음은 양손 번갈아).
- 레인은 음높이 흐름을 따른다 (올라가면 오른쪽, 내려가면 왼쪽, 같은 음은 같은 레인).
사용: python melody_easy.py out/Login.analysis.json out/Login.M.json stems/htdemucs_ft/Login
"""
import json, sys, bisect
import numpy as np
from chart_rules import skyline, Grid

GAP = 0.34       # (안 씀) 예전 솎아내기 간격
HOLD_MIN = 0.7   # 이 길이 이상 끄는 음만 롱노트


ATTACK_MIN = 0.3   # 주변 3초 타건 세기(상위 10%) 대비 이 비율 미만이면 '울림'으로 본다


def struck(ns, wav):
    """실제로 건반을 친 음만 남긴다.
    - 음 시작 ±50ms 안에 타건 어택(스펙트럼 플럭스 피크)이 약하면 잔향·배음으로 보고 뺀다.
    - 같은 음이 아직 울리는 중에 다시 잡힌 것은 어택이 아주 뚜렷할 때만 새 타건으로 인정."""
    import librosa
    y, sr = librosa.load(wav, sr=22050, mono=True)
    hop = 128
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, lag=2, max_size=3)
    tt = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=hop)

    def strength(t):
        i0, i1 = np.searchsorted(tt, [t - 0.05, t + 0.05])
        j0, j1 = np.searchsorted(tt, [t - 3, t + 3])
        return env[i0:max(i1, i0 + 1)].max() / (np.percentile(env[j0:j1], 90) + 1e-9)

    out = []
    for i, n in enumerate(ns):
        s = strength(n[0])
        ringing = any(p[2] == n[2] and p[1] > n[0] - 0.03 and n[0] - p[0] < 1.5 for p in ns[max(0, i - 12):i])
        if s < ATTACK_MIN or (ringing and s < 0.8):
            continue
        out.append(n)
    return out


def melody(A, stem="other", stem_dir=None):
    """피아노 오른손 윗줄(가장 높은 음)을 따라간다. 음 하나도 솎아내지 않는다."""
    st = A["stems"][stem]
    ns = sorted([n for n in st["notes"] if n[3] > 0.28], key=lambda n: n[0])
    if stem_dir:
        ns = struck(ns, f"{stem_dir}/{stem}.wav")
    ons = sorted(o[0] for o in st["onsets"])
    groups, cur = [], []
    for n in ns:
        if cur and n[0] - cur[0][0] >= 0.045:
            groups.append(cur); cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    grid = Grid(A["beats"], A["downbeats"])
    out, prev = [], None
    for g in groups:
        amax = max(x[3] for x in g)
        cand = [x for x in g if x[3] >= 0.6 * amax]
        top = max(cand, key=lambda x: x[2])
        # 윗줄 음이 아직 울리는 중에 그보다 낮은 음이 나오면 반주로 본다
        if prev and prev[1] - g[0][0] > 0.08 and prev[1] - prev[0] >= 0.4 and top[2] < prev[2] - 2:
            continue
        t = top[0]
        k = bisect.bisect_left(ons, t)
        near = [ons[q] for q in (k - 1, k) if 0 <= q < len(ons) and abs(ons[q] - t) < 0.05]
        if near:
            t = min(near, key=lambda o: abs(o - t))
        else:
            pos, kind = grid.snap(t)
            if top[3] < 0.42 and (kind == 3 or abs(grid.time_of(pos) - t) > 0.02):
                continue  # 온셋도 없고 16분 격자에서도 벗어난 음은 오검출로 본다
        if out and t - out[-1]["t"] < 0.09:
            if top[3] > out[-1]["amp"]:
                out[-1] = dict(t=out[-1]["t"], end=top[1], pitch=top[2], amp=top[3])
            continue
        out.append(dict(t=t, end=top[1], pitch=top[2], amp=top[3]))
        prev = top
    return out


def importance(m, beats, downs):
    def near(arr, t):
        i = bisect.bisect_left(arr, t)
        return min([abs(arr[j] - t) for j in (i - 1, i) if 0 <= j < len(arr)] or [9])
    s = m["amp"] + 0.4 * min(1.0, m["end"] - m["t"])
    if near(downs, m["t"]) < 0.04:
        s += 0.35
    elif near(beats, m["t"]) < 0.04:
        s += 0.2
    return s


def thin(ms, beats, downs, gap=GAP):
    order = sorted(range(len(ms)), key=lambda i: -importance(ms[i], beats, downs))
    taken = []
    for i in order:
        t = ms[i]["t"]
        j = bisect.bisect_left(taken, t)
        if (j > 0 and t - taken[j - 1] < gap) or (j < len(taken) and taken[j] - t < gap):
            continue
        taken.insert(j, t)
    keep = set(taken)
    return [m for m in ms if m["t"] in keep]


def lanes(ms):
    p = np.array([m["pitch"] for m in ms], float)
    ts = np.array([m["t"] for m in ms])
    out, prev = [], None
    for i, m in enumerate(ms):
        w = (ts > m["t"] - 4) & (ts < m["t"] + 4)
        pct = (p[w] < m["pitch"]).mean() + 0.5 * (p[w] == m["pitch"]).mean()
        l = min(3, int(pct * 4))
        if prev is not None:
            pl, pp = prev
            if m["pitch"] == pp:
                l = pl
            elif m["pitch"] > pp and l <= pl:
                l = min(3, pl + 1) if pl < 3 else 2
            elif m["pitch"] < pp and l >= pl:
                l = max(0, pl - 1) if pl > 0 else 1
        out.append(l)
        prev = (l, m["pitch"])
    return out


def build(A, stem_dir=None, stem="other"):
    from thumbify import thumbify
    ms = melody(A, stem=stem, stem_dir=stem_dir)
    ls = lanes(ms)
    # 빠른 음은 손을 번갈아 (왼손 0·1, 오른손 2·3)
    for i in range(1, len(ms)):
        if ms[i]["t"] - ms[i - 1]["t"] < 0.28 and (ls[i] < 2) == (ls[i - 1] < 2):
            up = ms[i]["pitch"] >= ms[i - 1]["pitch"]
            ls[i] = (2 if up else 1) if ls[i - 1] < 2 else (1 if not up else 2)
            if ls[i - 1] >= 2 and up:
                ls[i] = 1  # 오른손 다음 올라가도 손은 바꿔야 함
    notes = []
    for i, (m, l) in enumerate(zip(ms, ls)):
        nxt = ms[i + 1]["t"] if i + 1 < len(ms) else A["duration"]
        dur = min(m["end"], nxt - 0.15) - m["t"]
        notes.append([round(m["t"], 4), l, round(dur, 3) if dur >= 0.4 else 0])
    return thumbify(notes)


if __name__ == "__main__":
    A = json.load(open(sys.argv[1]))
    sd = sys.argv[3] if len(sys.argv) > 3 else None
    stem = "other"
    if len(sys.argv) > 4:  # 피아노 스템 분석 결과 (piano_feats.py)
        A["stems"]["piano"] = json.load(open(sys.argv[4]))
        stem = "piano"
    full = melody(A, stem=stem, stem_dir=sd)
    notes = build(A, sd, stem)
    json.dump({"method": "M", "notes": [{"t": n[0], "lane": n[1], "len": n[2]} for n in notes]}, open(sys.argv[2], "w"))
    print("melody notes", len(full), "-> easy", len(notes), "nps", round(len(notes) / A["duration"], 2),
          "holds", sum(1 for n in notes if n[2]), "lanes", np.bincount([n[1] for n in notes], minlength=4))
