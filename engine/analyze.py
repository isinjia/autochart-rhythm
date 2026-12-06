"""곡 분석: 박자(Beat This!), 스템별 음량·온셋, 음 추출(Basic Pitch), 구간 나누기.

사용: python analyze.py songs/Login.mp3 stems/htdemucs_ft/Login out/Login.analysis.json
"""
import sys, json, os, warnings
import numpy as np, librosa

warnings.filterwarnings("ignore")
SR = 22050
HOP = 256  # 약 11.6ms
STEMS = ["vocals", "other", "bass", "drums"]


def beats_of(path):
    from beat_this.inference import File2Beats
    f2b = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    beats, downbeats = f2b(path)
    return np.asarray(beats, float), np.asarray(downbeats, float)


def notes_of(path):
    import basic_pitch, os
    from basic_pitch.inference import predict
    onnx = os.path.join(os.path.dirname(basic_pitch.__file__), "saved_models/icassp_2022/nmp.onnx")
    _, _, ev = predict(path, onnx, onset_threshold=0.5, frame_threshold=0.3,
                       minimum_note_length=58, minimum_frequency=60, maximum_frequency=2000)
    return [[float(s), float(e), int(p), float(a)] for s, e, p, a, *_ in ev]


def stem_feats(y):
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, backtrack=False,
                                    pre_max=3, post_max=3, pre_avg=10, post_avg=10, delta=0.07, wait=4)
    t = librosa.frames_to_time(on, sr=SR, hop_length=HOP)
    s = env[on] / (np.percentile(env, 99) + 1e-9)
    return rms, [[float(a), float(b)] for a, b in zip(t, s)]


def drum_hits(y):
    """드럼 온셋을 저역(킥)/중역(스네어)/고역(하이햇)으로 분류."""
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP))
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    bands = {"kick": (20, 150), "snare": (150, 2500), "hat": (5000, 11000)}
    out = {}
    for k, (lo, hi) in bands.items():
        band = S[(f >= lo) & (f < hi)]
        env = np.maximum(0, np.diff(np.log1p(band * 20), axis=1, prepend=0)).sum(0)
        env /= np.percentile(env, 99) + 1e-9
        on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, pre_max=3, post_max=3,
                                        pre_avg=8, post_avg=8, delta=0.12 if k != "hat" else 0.08, wait=5)
        out[k] = [[float(librosa.frames_to_time(i, sr=SR, hop_length=HOP)), float(min(2, env[i]))] for i in on]
    return out


def sections_of(y, beats, downbeats, stem_rms):
    """마디 단위 특징(화성·음색·스템 음량)으로 구간 경계를 찾고, 비슷한 구간에 같은 라벨을 붙인다."""
    if len(downbeats) < 4:
        return [{"start": 0.0, "end": float(len(y) / SR), "label": "A"}]
    bars = list(downbeats) + [beats[-1] + (beats[-1] - beats[-2] if len(beats) > 1 else 0.5)]
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=512)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=512)
    fr = lambda t, hop: int(t * SR / hop)
    feats = []
    for a, b in zip(bars[:-1], bars[1:]):
        c = chroma[:, fr(a, 512):max(fr(a, 512) + 1, fr(b, 512))].mean(1)
        m = mfcc[1:, fr(a, 512):max(fr(a, 512) + 1, fr(b, 512))].mean(1)
        st = [r[fr(a, HOP):max(fr(a, HOP) + 1, fr(b, HOP))].mean() for r in stem_rms]
        feats.append(np.concatenate([c / (np.linalg.norm(c) + 1e-9), m / 60, np.array(st) * 8]))
    F = np.array(feats)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    S = Fn @ Fn.T
    n = len(F)
    K = 4  # 체커보드 반폭(마디)
    nov = np.zeros(n)
    for i in range(K, n - K + 1):
        a = S[i - K:i, i - K:i].mean() + S[i:i + K, i:i + K].mean()
        b = S[i - K:i, i:i + K].mean() * 2
        nov[i] = a - b
    bounds = [0]
    cand = sorted(range(n), key=lambda i: -nov[i])
    for i in cand:
        if nov[i] <= 0.25:
            break
        if i % 2:  # 2마디 단위 경계만
            continue
        if all(abs(i - b) >= 4 for b in bounds) and n - i >= 4:
            bounds.append(i)
    bounds = sorted(bounds) + [n]
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        segs.append({"bar0": a, "bar1": b, "start": float(bars[a]), "end": float(bars[b]), "vec": Fn[a:b].mean(0)})
    labels = []
    for i, s in enumerate(segs):
        lab = None
        for j in range(i):
            v1, v2 = s["vec"], segs[j]["vec"]
            if np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9) > 0.8 and abs((s["bar1"] - s["bar0"]) - (segs[j]["bar1"] - segs[j]["bar0"])) <= 4:
                lab = labels[j]
                break
        labels.append(lab or chr(ord("A") + len(set(labels))))
    for s, l in zip(segs, labels):
        s["label"] = l
        del s["vec"]
    return segs


def main(song, stem_dir, out):
    y, _ = librosa.load(song, sr=SR, mono=True)
    print("beats...", flush=True)
    beats, downbeats = beats_of(song)
    stems, rmss, res = {}, [], {}
    for s in STEMS:
        ys, _ = librosa.load(os.path.join(stem_dir, s + ".wav"), sr=SR, mono=True)
        rms, ons = stem_feats(ys)
        rmss.append(rms)
        stems[s] = {"onsets": ons}
        if s == "drums":
            stems[s]["hits"] = drum_hits(ys)
    n = min(len(r) for r in rmss)
    for s, r in zip(STEMS, rmss):
        stems[s]["rms"] = np.round(r[:n], 5).tolist()
    for s in ["vocals", "other", "bass"]:
        print("notes", s, flush=True)
        stems[s]["notes"] = notes_of(os.path.join(stem_dir, s + ".wav"))
    print("sections...", flush=True)
    secs = sections_of(y, beats, downbeats, [np.array(r[:n]) for r in rmss])
    res = {"song": os.path.basename(song), "duration": float(len(y) / SR), "rms_hop": HOP / SR,
           "beats": beats.round(4).tolist(), "downbeats": downbeats.round(4).tolist(),
           "sections": secs, "stems": stems}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"))
    ib = np.diff(beats)
    print(f"beats={len(beats)} bpm~{60 / np.median(ib):.2f} sections={[(s['label'], round(s['start'], 1)) for s in secs]}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
