"""두 엄지(왼손 = 1·2번 레인, 오른손 = 3·4번 레인)로 칠 수 있게 채보를 고친다.

규칙
- 동시치기는 최대 2개, 그리고 반드시 양손에 하나씩.
- 한 손이 롱노트를 누르는 동안 그 손에는 노트가 오지 않는다 (다른 손으로 옮김).
- 한 엄지가 연속으로 칠 수 있는 최소 간격 MIN_GAP. 더 빠르면 다른 손으로 옮기고,
  양손이 모두 바쁘면 그 노트는 뺀다.
- 롱노트 때문에 다른 손이 감당 못 할 만큼 노트가 몰리면 롱노트를 짧게 끊는다.
"""
MIN_GAP = 0.14   # 한 엄지 연타 최소 간격(초)
HOLD_MIN = 0.3


def hand(l):
    return 0 if l < 2 else 1


def other_lane(l, last_lane_other):
    """다른 손의 레인으로 옮김. 모양이 유지되게 거울 위치(0<->3, 1<->2)를 기본으로."""
    m = 3 - l
    return m


def thumbify(notes):
    """notes: [[t, lane, len], ...] -> 새 리스트"""
    ns = sorted([list(n) for n in notes], key=lambda n: (n[0], -n[2]))
    groups = []
    for n in ns:
        if groups and abs(groups[-1][0][0] - n[0]) < 0.004:
            groups[-1].append(n)
        else:
            groups.append([n])
    out = []
    hold_until = [-1.0, -1.0]
    hold_note = [None, None]
    last_t = [-9.0, -9.0]
    for g in groups:
        t = g[0][0]
        # 롱노트 중인 손 확인
        busy = [hold_until[h] > t - 0.02 for h in (0, 1)]
        placed = {}
        # 롱노트 우선, 그다음 원래 순서
        for n in sorted(g, key=lambda n: -n[2]):
            h = hand(n[1])
            cands = [h, 1 - h]
            done = False
            for hh in cands:
                if hh in placed:
                    continue
                if busy[hh]:
                    continue
                if t - last_t[hh] < MIN_GAP:
                    continue
                lane = n[1] if hh == h else other_lane(n[1], None)
                placed[hh] = [t, lane, n[2]]
                done = True
                break
            if not done and len(placed) == 0:
                # 롱노트에 막힌 경우: 롱노트를 이 노트 직전에서 끊고 그 손으로 친다
                for hh in (h, 1 - h):
                    hn = hold_note[hh]
                    if busy[hh] and hn is not None and t - last_t[hh] >= MIN_GAP:
                        new_len = round(t - 0.12 - hn[0], 4)
                        hn[2] = new_len if new_len >= HOLD_MIN else 0
                        hold_until[hh] = hn[0] + hn[2]
                        busy[hh] = False
                        placed[hh] = [t, n[1] if hh == h else other_lane(n[1], None), n[2]]
                        break
        for hh, n in placed.items():
            # 동시치기 중 롱노트는 한 손만 (다른 손 롱노트는 탭으로)
            if len(placed) == 2 and n[2] > 0 and placed[1 - hh][2] > 0:
                if hh == 1:
                    n[2] = 0
            out.append(n)
            last_t[hh] = t
            if n[2] > 0:
                hold_until[hh] = t + n[2]
                hold_note[hh] = n
                last_t[hh] = t + n[2]  # 롱노트가 끝나야 그 손이 다시 친다
    # 롱노트 끝이 HOLD_MIN보다 짧아진 것 정리
    for n in out:
        if 0 < n[2] < HOLD_MIN:
            n[2] = 0
        n[2] = round(n[2], 4)
    return sorted(out, key=lambda n: (n[0], n[1]))


def check(notes):
    """두 엄지 규칙 위반 수를 센다 (검증용)."""
    import collections
    by = collections.defaultdict(list)
    for n in notes:
        by[round(n[0], 3)].append(n)
    bad = {"3+chord": 0, "same-hand chord": 0, "same-hand fast": 0, "hold conflict": 0}
    last = [-9, -9]
    hold = [-1, -1]
    for t in sorted(by):
        g = by[t]
        if len(g) > 2:
            bad["3+chord"] += 1
        hs = [hand(n[1]) for n in g]
        if len(g) == 2 and hs[0] == hs[1]:
            bad["same-hand chord"] += 1
        for n in g:
            h = hand(n[1])
            if hold[h] > t + 0.01:
                bad["hold conflict"] += 1
            elif t - last[h] < MIN_GAP - 1e-6:
                bad["same-hand fast"] += 1
        for n in g:
            h = hand(n[1])
            last[h] = t + n[2]
            if n[2] > 0:
                hold[h] = t + n[2]
    return bad
