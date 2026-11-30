# Group DZ — Project S (speech recognition under real-time constraints)

## Members and contributions
| Member | Contributions |
|---|---|
| Sofia ZABOUR | Day 1, classical recogniser: isolated digits with GMM-HMMs (12 configurations, 4 degradations), n-gram language models (perplexity), connected digits with a bigram (λ, β, matched vs mismatched domain); decisions D1-D2; the slides (`slides.pdf`); presents the classical part. |
| Reda HADDADI | Day 2, neural models: the model zoo benchmark (`bench_model`: 6 models, batch 1 vs 16, the padding problem), CTC greedy decoding and the 3-gram sweep (`greedy_ctc`, `sweep`); decisions D3-D4; presents the neural part. |
| Massinissa SMAIL | Day 3, streaming: LocalAgreement-2 and the streaming clock (`local_agreement`, `simulate_streaming`, `stream_native`, `LocalAgreementSession`), our demo backends (`my_backends.py`), the streaming benchmark, replays and live demo; decision D5; final tag: day-1 beam pruning and `gmm_beam` benchmark (D6), noise limits study (D7), `REPORT.md`; presents the streaming part and the demo. |

## How to run
```bash
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "uvicorn[standard]" hypothesis pygtrie
pip install --no-deps pyctcdecode && pip install https://github.com/kpu/kenlm/archive/master.zip
python scripts/fetch_data.py                      # FSDD, LibriSpeech test-clean, 3-gram, demo models
pytest -m "d1 or d2 or d3 or stretch"             # 35 tests
bash run_smoke.sh                                 # small end-to-end pipeline, < 10 min (outputs in results/smoke/)
```
Set the milestone before every benchmark: `export DSP_MILESTONE=d1` (PowerShell: `$env:DSP_MILESTONE = "d1"`).
- **Day 1**: `python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part {isolated,lm,connected,beam,plot}`
- **Day 2**: `python -m speech.asr_benchmark --librispeech data/LibriSpeech --device cpu --batch 1 16 --models ...`; `python -m speech.ctc_lm --librispeech data/LibriSpeech --model facebook/wav2vec2-base-100h --arpa data/lm/3-gram.pruned.1e-7.arpa --device cpu`
- **Day 3**: `python -m speech.streaming_sim` (7 rows), then `--models student/ctc+3gram student/w2v2-960h+3gram student/zipformer-20M+lead1s reference/zipformer-20M-int8`; `python -m asr_demo.replay --librispeech data/LibriSpeech --n 8 --realtime --backends ...`; live demo: `python -m asr_demo.server`, then http://localhost:8000
- **Final** (limits study, `DSP_MILESTONE=final`): `python -m speech.limits_noise --librispeech data/LibriSpeech`, then `python -m speech.limits_noise --plot`
- Our demo systems: `my_backends.py`. Decisions: `DECISIONS.md` (D1 to D7). Report: `REPORT.md`. Slides: `slides.pdf`. Results: `results/results.jsonl`, `results/figures/`, `results/pareto.yaml`.
- Machine for every measurement: Linux cloudtop, Intel Xeon 2.2 GHz, 24 vCPU, no GPU (Python 3.12.16, torch 2.15.0).

---

# M2 ISD 26-27 — Data science — Projet S

Ce dépôt est le matériel étudiant du M2 ISD 26-27, Data science, Projet S (reconnaissance de la parole).

- Page du cours : https://ecampus.paris-saclay.fr/course/section.php?id=785660 (section Data science de https://ecampus.paris-saclay.fr/course/view.php?id=256459).
- Cours : ouvrez `lectures/L*.html` dans un navigateur. Les flèches font défiler, F passe en plein écran, N affiche les notes de l'orateur.
- Projet : `SUBJECT.md`, `SUBMISSION_SPEC.md`, `DECISIONS.md`, puis la mise en place ci-dessous.
- Les jeux de données sont téléchargés par `scripts/fetch_data.sh` et ne sont pas dans le dépôt.

# M2 ISD 26-27 — Data science — Project S

This repository is the student material for M2 ISD 26-27, Data science, Project S (speech recognition).

- Course page: https://ecampus.paris-saclay.fr/course/section.php?id=785660 (section Data science of https://ecampus.paris-saclay.fr/course/view.php?id=256459).
- Lectures: open `lectures/L*.html` in a browser. Arrows move, F fullscreen, N speaker notes.
- Project: `SUBJECT.md`, `SUBMISSION_SPEC.md`, `DECISIONS.md`, then the setup below.
- Datasets are downloaded by `scripts/fetch_data.sh` and are not in the repository.

# Project S — Speech recognition under real-time constraints (student bundle)

Start here: `SUBJECT.md` (what to do), `SUBMISSION_SPEC.md` (what to hand in), `DECISIONS.md` (template).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_data.sh data            # FSDD digits, LibriSpeech test-clean, 3-gram LM (speech data only)
pytest -m d1                               # failing tests = what you must implement on day 1
export DSP_MILESTONE=d1
python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part isolated --states 2 3 5 --mixes 1 2
python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part plot
```
Live demo (day 3, on your laptop): `python -m asr_demo.server` then open http://localhost:8000.
On Snowflake: see `snowflake/notebook_bootstrap.py` (first cell of your notebook).

| Folder | Content |
|---|---|
| `common/` | measurement harness (`bench.py`) and Pareto tools (`pareto.py`, one TODO) |
| `speech/` | pipeline stages; `TODO(mX)` stubs are yours, everything else is provided |
| `asr_demo/` | live demo: server, browser page, backend registry, replay tool |
| `tests/public/` | daily contracts (`pytest -m d2`; demo: `pytest -m stretch`) |
| `scripts/` | data download |
| `results/` | your measurements, figures, `pareto.yaml` |
