"""플레이 페이지 자료: out/곡.tiers.json → 두 엄지 판(thumbify) → play/charts.json"""
import json, sys, shutil
import numpy as np
from thumbify import thumbify, check
SONGS = [("라스트오리진", "LO_Dawn", "Dawn", 0, "#3b1d5e"), ("라스트오리진", "LO_NotOverToday", "Not over today", 0, "#5e1d2c"),
         ("라스트오리진", "LO_Faucre", "Faucre The Evil Overlord", 1, "#4a0f1f"), ("라스트오리진", "LO_LoverLover", "Lover Lover", 1, "#5e1d4f"),
         ("라스트오리진", "LO_Polaris", "북극성 (Eternity)", 1, "#12305e"),
         ("소울워커", "Login", "메인 테마", 0, "#16325e"), ("소울워커", "Amaryllis", "Amaryllis 보스 테마", 0, "#4a1d3f"), ("소울워커", "Edgar", "Edgar 보스 테마", 0, "#3f2a12"),
         ("소울워커", "SW_LeeNaBi", "LeeNaBi Theme", 0, "#1d4a5e"), ("소울워커", "SW_Area9", "AREA 9", 0, "#2b2f45"),
         ("소울워커", "SW_Boss1", "Boss Theme No.1", 0, "#4a1d0f"), ("소울워커", "SW_Dipluce", "Dipluce Horizon", 0, "#1d5e3a"),
         ("빠른 곡 (200 BPM)", "FAST_District6", "District6 레이드 보스", 0, "#5e1212"), ("빠른 곡 (200 BPM)", "FAST_Promises", "PROMISES (알투비트)", 1, "#3a125e")]
out = sys.argv[1]; D = {"songs": []}
for g, sid, title, vocal, color in SONGS:
    A = json.load(open(f"out/{sid}.analysis.json")); A.setdefault("duration", 0); T = json.load(open(f"out/{sid}.tiers.json")); b = np.array(A["beats"])
    bpm = 60 / np.median(np.diff(b)); bpm = bpm / 2 if bpm > 180 and not sid.startswith("FAST") else (bpm * 2 if sid.startswith("FAST") and bpm < 140 else bpm)
    ch = {}
    for k in ("EZ", "NM", "HD", "VH"):
        m = thumbify([list(n) for n in T[k]]); ch[k] = [[round(n[0], 3), n[1], round(n[2], 3)] for n in m]
        bad = check(m); assert sum(bad.values()) == 0, (sid, k, bad)
    D["songs"].append(dict(id=sid, group=g, title=title, vocal=vocal, color=color, file=f"songs/{sid}.mp3", duration=round(A["duration"], 2), bpm=round(float(bpm), 1), charts=ch))
    shutil.copy(f"songs/{sid}.mp3", f"{out}/songs/{sid}.mp3")
    print(sid, {k: len(v) for k, v in ch.items()}, round(float(bpm), 1))
json.dump(D, open(f"{out}/charts.json", "w"), ensure_ascii=False, separators=(",", ":"))
