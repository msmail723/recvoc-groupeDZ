"""Final limits study: how do our systems degrade in white noise, and does the external 3-gram help more when the
acoustics are poor, as it did on day 1?

One factor changes, the signal-to-noise ratio (SNR); everything else is fixed: the same 20 LibriSpeech test-clean
utterances as the day-3 benchmark (speech.data.load_librispeech, seed 0), the same white-noise generator as day 1
(speech.degrade.degrade, kind "noise", seed 0), the same machine, and the replay harness of the demo
(asr_demo.replay: 100 ms chunks, then release). Rows: task demo_replay, recording "<id>_<condition>".

    export DSP_MILESTONE=final        # PowerShell: $env:DSP_MILESTONE = "final"
    python -m speech.limits_noise --librispeech data/LibriSpeech     # writes the noisy copies to data/, replays them
    python -m speech.limits_noise --plot                             # table + results/figures/limits_noise.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

CONDITIONS = {"clean": None, "snr20": 20, "snr10": 10, "snr5": 5}  # name -> SNR in dB (None = original audio)
BACKENDS = ["hf/wav2vec2-base-960h",              # CTC, greedy, no LM (the acoustic model of D3)
            "student/w2v2-960h+3gram",            # the same acoustic model + our 3-gram (alpha=0.5, beta=1, beam 10)
            "reference/fastconformer-114M-int8"]  # our deployment choice (D5)


def write_conditions(librispeech: Path, out: Path, n: int) -> dict[str, Path]:
    """One folder per condition, with <id>_<condition>.wav and its reference <id>_<condition>.txt."""
    from speech.data import load_librispeech
    from speech.degrade import degrade
    items = load_librispeech(librispeech, n=n)
    folders = {}
    for cond, snr in CONDITIONS.items():
        folder = out / cond
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)  # the same noise sequence for every condition: only the SNR changes
        for d in items:
            y = d["audio"] if snr is None else degrade(d["audio"], d["sr"], "noise", rng=rng, snr_db=snr)
            y = y / max(1.0, float(np.abs(y).max()))  # avoid clipping when the wav is written
            sf.write(folder / f"{d['id']}_{cond}.wav", y.astype(np.float32), d["sr"])
            (folder / f"{d['id']}_{cond}.txt").write_text(d["text"].lower(), encoding="utf-8")
        folders[cond] = folder
    return folders


def summarise(jsonl: Path, out: Path) -> pd.DataFrame:
    """Corpus WER per (backend, condition) from the demo_replay rows of milestone 'final':
    sum of word errors / sum of reference words (each row's WER weighted by its reference length)."""
    from speech.data import normalise
    rows = [json.loads(line) for line in jsonl.open(encoding="utf-8")]
    rows = [r for r in rows if r.get("task") == "demo_replay" and r.get("cfg_milestone") == "final"
            and str(r.get("cfg_recording", "")).rsplit("_", 1)[-1] in CONDITIONS]
    table = []
    for r in rows:
        cond = r["cfg_recording"].rsplit("_", 1)[-1]
        n_words = len(normalise((out / cond / f"{r['cfg_recording']}.txt").read_text(encoding="utf-8")).split())
        table.append(dict(model=r["model"], condition=cond, snr_db=CONDITIONS[cond], n_words=n_words,
                          errors=r["wer"] * n_words, wait_ms=r["final_latency_ms"]))
    df = pd.DataFrame(table)
    g = df.groupby(["model", "condition"], sort=False).agg(n_utts=("n_words", "size"), n_words=("n_words", "sum"),
                                                          errors=("errors", "sum"), wait_p50_ms=("wait_ms", "median"))
    g["wer"] = g.errors / g.n_words
    return g.reset_index()


def plot(summary: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = list(CONDITIONS)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, g in summary.groupby("model", sort=False):
        g = g.set_index("condition").reindex(order)
        ax.plot(range(len(order)), 100 * g.wer, "o-", label=model)
    ax.set_xticks(range(len(order)), ["clean", "20 dB", "10 dB", "5 dB"])
    ax.set_xlabel("white noise, signal-to-noise ratio (lower = noisier)")
    ax.set_ylabel("WER (%)")
    ax.set_yscale("log")
    ax.set_yticks([2, 3, 5, 10, 20, 50], ["2", "3", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_title("Limits study: the same 20 utterances in white noise")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--librispeech", type=Path, default=None, help="LibriSpeech root: write the copies and replay")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("data/limits_noise"))
    ap.add_argument("--backends", nargs="+", default=BACKENDS)
    ap.add_argument("--jsonl", type=Path, default=Path("results/results.jsonl"))
    ap.add_argument("--plot", action="store_true", help="summarise the rows and draw the figure")
    a = ap.parse_args()
    if a.librispeech:
        from asr_demo.replay import replay
        for cond, folder in write_conditions(a.librispeech, a.out, a.n).items():
            print(f"[{cond}] replaying {a.n} utterances through {len(a.backends)} backends", flush=True)
            replay(folder, a.backends, realtime=False, jsonl=a.jsonl)
    if a.plot:
        s = summarise(a.jsonl, a.out)
        s.to_csv("results/limits_noise.csv", index=False)
        print(s.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        plot(s, Path("results/figures/limits_noise.png"))


if __name__ == "__main__":
    main()
