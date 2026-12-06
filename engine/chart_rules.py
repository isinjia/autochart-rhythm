"""방식 C: 주인공 소리를 구간마다 고르고, 그 소리를 따라 4레인 채보를 규칙으로 만든다.

사용: python chart_rules.py out/Login.analysis.json out/Login.C.json
"""
import sys, json, math
import numpy as np

DIFF = {
    #          최소간격  같은레인  16분허용강도 동시치기  롱노트(박)  목표 초당노트(조용함~최고조)
    "easy":   dict(gap=0.26, jack=0.45, sub16=9.0, chord=None, hold=1.0, nps=(1.2, 3.2), fill=False),
    "normal": dict(gap=0.15, jack=0.30, sub16=0.55, chord="downbeat", hold=0.75, nps=(2.2, 5.5), fill=False),
    "hard":   dict(gap=0.085, jack=0.19, sub16=0.0, chord="beat", hold=0.5, nps=(3.5, 9.0), fill=True),
}
MELODIC = ["vocals", "other", "bass"]


# ---------- 박자 격자 ----------
class Grid:
    def __init__(self, beats, downbeats):
        b = np.asarray(beats, float)
        # 너무 가까운 중복 박 제거
        med = np.median(np.diff(b))
        keep = [0]
        for i in range(1, len(b)):
            if b[i] - b[keep[-1]] > 0.4 * med:
                keep.append(i)
        b = b[keep]
        # 한 마디에 2박으로 잡히면 반 템포로 본 것: 박 사이에 박을 끼워 두 배로
        dbs = np.asarray(downbeats, float)
        per_bar = [((b >= a) & (b < c)).sum() for a, c in zip(dbs[:-1], dbs[1:]) if c - a > 0.5 * med]
        self.doubled = bool(per_bar) and np.median(per_bar) <= 2 and 60 / med < 110
        if self.doubled:
            mid = (b[:-1] + b[1:]) / 2
            b = np.sort(np.concatenate([b, mid]))
        # Beat This! 출력은 20ms 단위라, 주변 ±8박 직선 맞춤으로 미세 보정
        idx = np.arange(len(b))
        sm = b.copy()
        for i in range(len(b)):
            lo, hi = max(0, i - 8), min(len(b), i + 9)
            if hi - lo >= 5:
                p = np.polyfit(idx[lo:hi], b[lo:hi], 1)
                r = b[lo:hi] - np.polyval(p, idx[lo:hi])
                if np.abs(r).max() < 0.03:  # 템포가 고른 구간만 보정
                    sm[i] = np.polyval(p, i)
        self.b = sm
        self.db = set(int(np.argmin(np.abs(sm - d))) for d in downbeats)
        self.spb = float(np.median(np.diff(sm)))

    def beat_pos(self, t):
        b = self.b
        if t <= b[0]:
            return (t - b[0]) / self.spb
        if t >= b[-1]:
            return len(b) - 1 + (t - b[-1]) / self.spb
        i = int(np.searchsorted(b, t) - 1)
        return i + (t - b[i]) / (b[i + 1] - b[i])

    def time_of(self, pos):
        b = self.b
        i = int(math.floor(pos))
        f = pos - i
        if i < 0:
            return b[0] + pos * self.spb
        if i >= len(b) - 1:
            return b[-1] + (pos - (len(b) - 1)) * self.spb
        return b[i] + f * (b[i + 1] - b[i])

    def snap(self, t, allow16=True):
        """가장 가까운 격자(16분/8분, 셋잇단)로 맞춤. (위치, 격자 종류) 반환."""
        p = self.beat_pos(t)
        i = math.floor(p)
        f = p - i
        opts = [(k / 4, 4) for k in range(5)] if allow16 else [(k / 2, 2) for k in range(3)]
        opts += [(1 / 3, 3), (2 / 3, 3)]
        best = None
        for q, kind in opts:
            err = abs(f - q) * self.spb
            if kind == 3:
                err = err * 1.8 + 0.006  # 셋잇단은 확실할 때만
            if best is None or err < best[0]:
                best = (err, q, kind)
        return round(i + best[1], 4), best[2]

    def weight(self, pos):
        f = pos - math.floor(pos)
        i = int(round(pos)) if abs(f) < 1e-3 or abs(f - 1) < 1e-3 else None
        if i is not None:
            return 1.25 if i in self.db else 1.0
        if abs(f - 0.5) < 1e-3:
            return 0.8
        return 0.55


# ---------- 주인공 소리 고르기 ----------
def choose_leads(A, grid):
    hop = A["rms_hop"]
    st = A["stems"]
    rms = {s: np.asarray(st[s]["rms"]) for s in st}
    total = sum(rms.values()) + 1e-9
    ref = np.percentile(total, 95)
    p95 = {s: ref for s in st}  # 곡 전체 음량 기준 (조용한 스템이 과대평가되지 않게)
    out, prev = [], None
    for sec in A["sections"]:
        a, b = int(sec["start"] / hop), int(sec["end"] / hop)
        beats_in = max(1.0, (sec["end"] - sec["start"]) / grid.spb)
        scores = {}
        for s in MELODIC:
            r = rms[s][a:b]
            if len(r) == 0:
                continue
            act = float((r > 0.12 * p95[s]).mean())
            share = float((r / total[a:b]).mean())
            ns = [n for n in st[s]["notes"] if sec["start"] <= n[0] < sec["end"] and n[3] > 0.25]
            on = sorted(set(round(grid.beat_pos(n[0]) * 4) for n in ns))
            npb = len(on) / beats_in
            sky = skyline(ns)
            iv = np.abs(np.diff([n[2] for n in sky])) if len(sky) > 2 else np.array([0])
            melodic = float(np.clip(np.mean(np.minimum(iv, 7)) / 3.5, 0, 1))
            playable = math.exp(-0.5 * (math.log((npb + 0.05) / 1.5) / 0.8) ** 2)
            sc = 1.3 * act + 2.5 * share + 0.7 * playable + 0.5 * melodic
            if s == "vocals" and act > 0.3:
                sc += 0.6  # 사람은 노래를 가장 먼저 듣는다
            if s == "bass":
                sc -= 0.5
            scores[s] = round(sc, 3)
        best = max(scores, key=scores.get) if scores else "drums"
        dr = rms["drums"][a:b]
        if scores and max(scores.values()) < 0.9 and len(dr) and dr.mean() > 0.1 * p95["drums"]:
            best = "drums"
        if prev in scores and scores[best] - scores[prev] < 0.15:
            best = prev  # 비슷하면 바꾸지 않는다 (흐름 유지)
        prev = best
        out.append(dict(sec, lead=best, scores=scores))
    return out


def skyline(notes):
    """화음·반주 속에서 멜로디 한 줄 고르기.
    같은 시점(40ms 안)에 시작한 음들 중 '크고, 높고, 직전 음과 가까운' 음을 고른다."""
    notes = sorted(notes, key=lambda n: n[0])
    groups, cur = [], []
    for n in notes:
        if cur and n[0] - cur[0][0] >= 0.04:
            groups.append(cur); cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    res, prev = [], None
    for g in groups:
        amax = max(x[3] for x in g)
        def sc(x):
            v = x[3] / (amax + 1e-9) + 0.02 * (x[2] - 60)
            if prev is not None:
                v -= 0.025 * min(12, abs(x[2] - prev[2]))
            return v
        best = max(g, key=sc)
        # 짧은 반주 음(약함)은 멜로디로 보지 않는다
        if best[3] < 0.3 and (best[1] - best[0]) < 0.08:
            continue
        res.append(best)
        prev = best
    return res


# ---------- 노트 후보 ----------
def candidates(A, grid, secs):
    st = A["stems"]
    hits = st["drums"]["hits"]
    cands = []
    for sec in secs:
        lead = sec["lead"]
        inside = lambda t: sec["start"] - 0.03 <= t < sec["end"] - 0.03
        if lead == "drums":
            for kind, w in (("kick", 1.0), ("snare", 0.95), ("hat", 0.35)):
                for t, s in hits[kind]:
                    if inside(t):
                        cands.append(dict(t=t, pitch=None, dur=0, s=s * w, src=kind, sec=sec))
        else:
            ons = [o for o in st[lead]["onsets"] if inside(o[0])]
            ns = skyline([n for n in st[lead]["notes"] if inside(n[0]) and n[3] > 0.2])
            used = set()
            for n in ns:
                # 음 추출 시작점을 스템 온셋에 맞춰 더 정확하게
                t = n[0]
                near = [o for o in ons if abs(o[0] - t) < 0.05]
                if near:
                    o = min(near, key=lambda o: abs(o[0] - t))
                    t = o[0]
                    used.add(o[0])
                cands.append(dict(t=t, pitch=n[2], dur=n[1] - n[0], s=n[3] * 1.2, src=lead, sec=sec))
            # 같은 음 반복(가사 음절 등)은 음 추출이 놓치기 쉬워 온셋으로 보충
            for o in ons:
                if o[0] in used or o[1] < 0.25:
                    continue
                if any(abs(c["t"] - o[0]) < 0.07 for c in cands[-40:]):
                    continue
                act = [n for n in ns if n[0] <= o[0] <= n[1]]
                cands.append(dict(t=o[0], pitch=act[-1][2] if act else None, dur=0, s=o[1] * 0.8, src=lead, sec=sec))
        # 보조: 킥·스네어 (강세, 빈 곳 채우기)
        for kind in ("kick", "snare"):
            for t, s in hits[kind]:
                if inside(t):
                    cands.append(dict(t=t, pitch=None, dur=0, s=s * 0.6, src="fill-" + kind, sec=sec))
    return sorted(cands, key=lambda c: c["t"])


# ---------- 노트 고르기 ----------
def select(cands, grid, secs, A, d):
    hop = A["rms_hop"]
    mix = sum(np.asarray(A["stems"][s]["rms"]) for s in A["stems"])
    lo_e, hi_e = np.percentile(mix, 20), np.percentile(mix, 97)
    slots = {}
    for c in cands:
        allow16 = c["s"] >= d["sub16"]
        pos, kind = grid.snap(c["t"], allow16)
        c["pos"], c["kind"] = pos, kind
        main = not c["src"].startswith("fill")
        c["prio"] = c["s"] * grid.weight(pos) * (1.0 if main else 0.5)
        k = round(pos * 12)
        if k not in slots or (main, c["prio"]) > (not slots[k]["src"].startswith("fill"), slots[k]["prio"]):
            if k in slots and slots[k]["src"].startswith("fill") and main:
                c["accent"] = slots[k]["src"]
            elif k in slots and main and not slots[k]["src"].startswith("fill"):
                pass
            slots[k] = c
        elif main is False and k in slots:
            slots[k]["accent"] = c["src"]
    chosen = []
    # 마디 단위로 밀도 제한
    by_bar = {}
    for c in slots.values():
        by_bar.setdefault(int(c["pos"] // 4), []).append(c)
    for bar, cs in sorted(by_bar.items()):
        t0, t1 = grid.time_of(bar * 4), grid.time_of(bar * 4 + 4)
        e = mix[int(t0 / hop):max(int(t0 / hop) + 1, int(t1 / hop))].mean()
        e = float(np.clip((e - lo_e) / (hi_e - lo_e + 1e-9), 0, 1))
        target = (d["nps"][0] + (d["nps"][1] - d["nps"][0]) * e) * (t1 - t0)
        mains = [c for c in cs if not c["src"].startswith("fill")]
        fills = [c for c in cs if c["src"].startswith("fill")]
        pick = sorted(mains, key=lambda c: -c["prio"])[:max(1, int(round(target)))]
        if d["fill"] and len(pick) < target * 0.6:
            # 주인공이 쉬는 마디는 드럼으로 정박만 채운다
            fl = [c for c in fills if abs(c["pos"] - round(c["pos"] * 2) / 2) < 1e-3]
            pick += sorted(fl, key=lambda c: -c["prio"])[:int(target * 0.6) - len(pick)]
        chosen += pick
    chosen.sort(key=lambda c: c["pos"])
    # 최소 간격
    res = []
    for c in chosen:
        t = grid.time_of(c["pos"])
        c["time"] = t
        if res and t - res[-1]["time"] < d["gap"]:
            if c["prio"] > res[-1]["prio"] * 1.3:
                res[-1] = c
            continue
        res.append(c)
    return res


# ---------- 레인 배치 ----------
def hand(l):
    return 0 if l < 2 else 1


def assign_lanes(notes, grid, d, diff):
    held = {}  # lane -> 끝 시각
    memo = {}  # (구간 라벨, 구간 내 상대 위치) -> 레인들 : 반복 구간 패턴 재사용
    sec_first = {}
    hist = []
    prev = None
    pitches = [n["pitch"] for n in notes if n["pitch"] is not None]
    pmed = float(np.median(pitches)) if pitches else 64
    for i, n in enumerate(notes):
        t = n["time"]
        for l in list(held):
            if held[l] < t - 0.02:
                del held[l]
        sec = n["sec"]
        lab = sec["label"]
        sec_first.setdefault(sec["start"], grid.beat_pos(sec["start"]))
        rel = round((n["pos"] - sec_first[sec["start"]]) * 12)
        key = (lab, rel, n["pitch"])
        lanes = None
        if key in memo and (lab, sec["start"]) != memo[key][1]:
            cand = memo[key][0]
            if valid(cand, t, prev, held, d):
                lanes = cand
        if lanes is None:
            lanes = [best_lane(n, prev, hist, held, d, pmed)]
            if want_chord(n, d, grid, notes, i):
                p = partner(lanes[0], prev, held, d, t, hist)
                if p is not None:
                    lanes.append(p)
        memo.setdefault(key, (lanes, (lab, sec["start"])))
        n["lanes"] = lanes
        hist += lanes
        prev = n
        # 롱노트
        n["len"] = 0.0
        if n["dur"] > 0 and len(lanes) == 1:
            nxt = notes[i + 1]["time"] if i + 1 < len(notes) else t + 4
            end_pos, _ = grid.snap(n["time"] + n["dur"])
            end = grid.time_of(end_pos)
            beats_len = (end_pos - n["pos"])
            gap_ok = (nxt - t) >= 0.6 * (end - t) or diff == "hard" and (nxt - t) >= 0.4
            if beats_len >= d["hold"] and end - t >= 0.35 and gap_ok:
                # 다음 노트가 같은 손이면 그 전에 끝낸다 (쉬운 난이도는 항상)
                limit = nxt - grid.spb / 4 if diff != "hard" else end
                end = min(end, limit) if diff != "hard" else end
                if end - t >= 0.3:
                    n["len"] = round(end - t, 4)
                    held[lanes[0]] = end
    return notes


def valid(lanes, t, prev, held, d):
    for l in lanes:
        if l in held:
            return False
        if prev and l in prev["lanes"] and t - prev["time"] < d["jack"]:
            return False
    return True


def best_lane(n, prev, hist, held, d, pmed):
    t = n["time"]
    costs = []
    for L in range(4):
        c = 0.0
        if L in held:
            c += 100
        if prev is None:
            if n["pitch"] is not None:
                c += abs(L - np.clip((n["pitch"] - pmed) / 4 + 1.5, 0, 3))
        else:
            pl = prev["lanes"][0]
            dt = t - prev["time"]
            mv = L - pl
            if any(L == x for x in prev["lanes"]) and dt < d["jack"]:
                c += 20
            dp = None
            if n["pitch"] is not None and prev["pitch"] is not None:
                dp = n["pitch"] - prev["pitch"]
            if dp is not None and dp > 0.5:
                c += 0 if mv > 0 else (3.0 if mv == 0 else 3.5)
                if dp >= 5 and abs(mv) == 1:
                    c += 0.4
            elif dp is not None and dp < -0.5:
                c += 0 if mv < 0 else (3.0 if mv == 0 else 3.5)
                if dp <= -5 and abs(mv) == 1:
                    c += 0.4
            elif dp is not None:  # 같은 음 반복
                if dt >= d["jack"]:
                    c += 0 if mv == 0 else 1.0
                else:
                    pp = hist[-2] if len(hist) >= 2 else None
                    c += 0 if L == pp else 1.2  # 트릴
            else:  # 음높이 없는 소리(드럼)
                if n["src"].endswith("kick") or n["src"] == "kick":
                    c += 0.5 * L / 3
                elif "snare" in n["src"]:
                    c += 0.5 * (3 - L) / 3
                c += 0.3 * abs(mv)
            if dt < 0.14 and hand(L) == hand(pl) and mv != 0:
                c += 1.5  # 빠른 연속은 손을 바꾼다
            if abs(mv) >= 2:
                c += 0.3 * (abs(mv) - 1)
            # 계단이 3번 넘게 이어지면 꺾기
            if len(hist) >= 3:
                h = hist[-3:] + [L]
                steps = np.sign(np.diff(h))
                if abs(steps.sum()) == 3:
                    c += 0.9
        c += 0.35 * hist[-6:].count(L)
        costs.append(c)
    return int(np.argmin(costs))


def want_chord(n, d, grid, notes, i):
    if d["chord"] is None or not n.get("accent"):
        return False
    f = n["pos"] - math.floor(n["pos"])
    on_beat = f < 1e-3
    if not on_beat:
        return False
    bi = int(round(n["pos"]))
    if d["chord"] == "downbeat" and bi not in grid.db:
        return False
    if d["chord"] == "beat" and not (bi in grid.db or bi % 2 == 0):
        return False
    # 앞뒤가 너무 촘촘하면 동시치기 안 함
    for j in (i - 1, i + 1):
        if 0 <= j < len(notes) and abs(notes[j]["time"] - n["time"]) < 0.17:
            return False
    return True


def partner(main, prev, held, d, t, hist):
    best, bc = None, 1e9
    for L in range(4):
        if L == main or L in held:
            continue
        if prev and L in prev["lanes"] and t - prev["time"] < d["jack"]:
            continue
        c = (0 if hand(L) != hand(main) else 1.0) + 0.3 * hist[-6:].count(L)
        if c < bc:
            best, bc = L, c
    return best


def build(A):
    grid = Grid(A["beats"], A["downbeats"])
    secs = choose_leads(A, grid)
    cands = candidates(A, grid, secs)
    charts = {}
    for diff, d in DIFF.items():
        cs = [dict(c) for c in cands]
        notes = select(cs, grid, secs, A, d)
        notes = assign_lanes(notes, grid, d, diff)
        out = []
        for n in notes:
            for k, l in enumerate(n["lanes"]):
                out.append({"t": round(n["time"], 4), "lane": l, "len": n["len"] if k == 0 else 0, "src": n["src"]})
        charts[diff] = out
    bpm = 60 / grid.spb
    return {
        "song": A["song"], "method": "C", "bpm": round(bpm, 2),
        "beats": [round(x, 4) for x in grid.b.tolist()], "downbeats": A["downbeats"],
        "sections": [{k: s[k] for k in ("start", "end", "label", "lead", "scores")} for s in secs],
        "charts": charts,
    }


if __name__ == "__main__":
    A = json.load(open(sys.argv[1]))
    R = build(A)
    json.dump(R, open(sys.argv[2], "w"))
    for s in R["sections"]:
        print(f"{s['start']:7.2f}-{s['end']:7.2f} {s['label']} 주인공={s['lead']:6s} {s['scores']}")
    for k, v in R["charts"].items():
        holds = sum(1 for n in v if n["len"] > 0)
        dur = max(n["t"] for n in v) - min(n["t"] for n in v)
        print(k, "notes", len(v), "holds", holds, "nps %.2f" % (len(v) / dur), "lanes", [sum(1 for n in v if n["lane"] == i) for i in range(4)])
