"""단선율 주인공 소리(노래·리드 악기) 스템에서 멜로디 음 뽑기.
피아노가 아닌 리드는 한 번에 한 음만 내므로, 음높이 추적(pYIN)으로 '음이 바뀌는 순간'과 '다시 소리 내는 순간'을 노트로 잡는다.
(여러 음을 한꺼번에 뽑는 방식은 길게 끄는 음을 여러 조각으로 쪼개서 노트가 과하게 나온다.)

반환: [{t, end, pitch, amp}], 시각은 스템 시간축."""
import numpy as np, librosa

SR, HOP = 22050, 256
MIN_DUR = 0.07        # 이보다 짧은 음은 꾸밈·흔들림으로 보고 뺀다
REATTACK = 0.45       # 같은 음이 이어지는 중에도 어택이 이만큼 뚜렷하면 새 음


def mono_notes(wav, fmin=110.0, fmax=1760.0, rms_floor=0.15):
    y, _ = librosa.load(wav, sr=SR, mono=True)
    f0, vf, vp = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=SR, frame_length=2048, hop_length=HOP)
    t = librosa.times_like(f0, sr=SR, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0][:len(f0)]
    ref = np.percentile(rms, 90)
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)[:len(f0)]
    env = env / (np.percentile(env, 99) + 1e-9)
    ok = vf & (rms > rms_floor * ref) & (vp > 0.1)
    m = np.where(ok, np.round(librosa.hz_to_midi(np.where(ok, f0, 440.0))), -1).astype(int)
    # 흔들림(비브라토) 때문에 1~3프레임 튀는 값은 양옆 값으로
    for k in (1, 2, 3):
        for i in range(k, len(m) - k):
            if m[i - 1] == m[i + k] and m[i] != m[i - 1] and all(m[i + j] != m[i - 1] for j in range(k)) and m[i - 1] >= 0:
                m[i:i + k] = m[i - 1]
    notes, i = [], 0
    while i < len(m):
        if m[i] < 0: i += 1; continue
        j = i
        while j + 1 < len(m) and m[j + 1] == m[i]: j += 1
        notes.append([i, j]); i = j + 1
    out = []
    for a, b in notes:
        # 같은 음 안에서 뚜렷한 재어택이 있으면 나눈다
        cuts = [a]
        pk = [k for k in range(a + 6, b - 4) if env[k] >= REATTACK and env[k] == env[max(a, k - 4):k + 5].max()]
        for k in pk:
            if k - cuts[-1] >= int(0.12 * SR / HOP): cuts.append(k)
        cuts.append(b + 1)
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            dur = (c1 - c0) * HOP / SR
            if dur < MIN_DUR: continue
            out.append(dict(t=float(t[c0]), end=float(t[c1 - 1]) + HOP / SR, pitch=int(m[a]), amp=float(rms[c0:c1].max() / (ref + 1e-9)),
                            att=float(env[max(0, c0 - 3):c0 + 4].max())))
    # 옥타브 튐 정리: 앞뒤 음과 같은 음이름인데 한 옥타브 떨어진 짧은 음은 앞 음에 붙인다
    res = []
    for n in out:
        if res and n["t"] - res[-1]["end"] < 0.06 and abs(n["pitch"] - res[-1]["pitch"]) in (12, 24) and n["end"] - n["t"] < 0.2:
            res[-1]["end"] = n["end"]; continue
        if res and n["t"] - res[-1]["end"] < 0.05 and n["pitch"] == res[-1]["pitch"] and n["att"] < REATTACK:
            res[-1]["end"] = n["end"]; continue
        res.append(n)
    return res


if __name__ == "__main__":
    import sys, json
    ns = mono_notes(sys.argv[1]); json.dump(ns, open(sys.argv[2], "w"))
    tt = np.array([n["t"] for n in ns]); print("notes", len(ns), "per 20s", [int(((tt >= a) & (tt < a + 20)).sum()) for a in range(0, 120, 20)])
    print(" ".join(f"{n['t']:.2f}:{n['pitch']}({n['end'] - n['t']:.1f})" for n in ns if n["t"] < 26))
