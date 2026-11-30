# Report — Project S, group DZ: speech recognition under real-time constraints

Sofia ZABOUR · Reda HADDADI · Massinissa SMAIL — M2 ISD, Data science. Every number below comes from a row of
`results/results.jsonl` (written by the provided scripts) or from a figure in `results/figures/`; each choice is
an entry of `DECISIONS.md` (D1 to D7).

## Task and constraints

**The question** (`SUBJECT.md`): how much does knowledge of the language add to what the acoustics hear, what does
it cost, and which system should run on a laptop for a push-to-talk assistant (press, speak, release, wait for the
text)?

**Constraints we worked under.**
- **CPU only.** Every measurement ran on the same Linux cloudtop (Intel Xeon 2.2 GHz, 24 vCPU, no GPU). No neural
  model was trained: we chose, configured and measured pre-trained ones.
- **One budget per day, fixed from the use case before looking at the fronts.**

| Day | Task | Quality | Cost | Budget |
|---|---|---|---|---|
| d1 | isolated digits (FSDD) | accuracy ↑ | mean latency per word ↓ | 300 ms |
| d2 | English sentences, offline (LibriSpeech test-clean) | WER ↓ | p90 latency per sentence ↓ | 1000 ms (a ~7 s sentence, at most 1 s wait) |
| d3 | push-to-talk streaming | WER of the committed text ↓ | median wait after release `finish_p50` ↓ | 0.25 s (a natural pause between turns is 0.2-0.3 s) |

**Our answer in three sentences.**
1. Language knowledge helps most when the acoustics hesitate: on day 1, at 20 dB, a digit bigram takes the WER
   from 25.7 % to 9.4 %; on day 2, a 3-gram takes a weak CTC model from 6.0 % to 3.7 %. Listened to too much or
   trained on another domain, it hurts (1.7 % → 8.1 %), and it cannot rescue very poor acoustics (D7).
2. An explicit language model costs almost nothing (no extra state for the bigram, ~8 ms per sentence for the
   3-gram); the cost lies in the acoustic network and in streaming: Whisper small, with its implicit language model,
   reaches 3.1 %, but with a p90 latency of 7.4 s per sentence.
3. For push-to-talk we deploy the streaming transducer fastconformer: 2.1 % WER and a 0.205 s median wait on 20
   sentences, a constant wait whatever the length, and the most robust system in noise (9.9 % at 5 dB, D7).

## Method

**Day 1, classical recogniser** (FSDD spoken digits).
- Acoustic model: MFCC (39 numbers per frame) and one GMM-HMM per digit, 12 configurations (2, 3, 5 or 8 states ×
  1, 2 or 4 Gaussians), clean and under 4 degradations (white noise, babble, reverberation, telephone) → **D1**.
- Language model: n-gram perplexity against order, training size and smoothing on a digit grammar with 2nd-order
  structure; connected digits decoded by Viterbi in a word loop (`WordLoopDecoder`) with a bigram weighted by λ and
  a word penalty β → **D2**. Implementing it revealed a bug in the provided training code: an empty Gaussian of the
  silence model produced NaNs and a 100 % WER, which `_repair_dead_components` fixes (to report to the instructor).
- Beam pruning (instructor's update, 30 November): score beam Ω and top-N beam in the same Viterbi decoder → **D6**.

**Day 2, neural models** (LibriSpeech test-clean).
- Model zoo: 6 pre-trained models from 4 families (Whisper tiny/base/small, distil-Whisper small, wav2vec2-base CTC,
  Moonshine tiny), batch 1 and batch 16 (`bench_model`) → **D3**.
- External language model for CTC: greedy decoding (`greedy_ctc`), beam search, and beam search + KenLM 3-gram
  (shallow fusion, weight α, word bonus β), 40 decoders (`sweep`) → **D4**.

**Day 3, streaming and deployment.**
- Re-decoding of offline models with our LocalAgreement-2 (commit the longest common prefix of the last two
  hypotheses, never retract), steps of 0.5, 1 and 2 s, against natively streaming transducers (fastconformer,
  zipformer, and our zipformer with 1 s of leading silence) → **D5**.
- A prediction of the wait written before the demo, then checked by real-time replays and a live demo.

**Final.** A controlled limits study in white noise on the deployed system and on our best wav2vec2 systems → **D7**.

## Benchmark protocol

| | Day 1 | Day 2 | Day 3 | Final |
|---|---|---|---|---|
| Data | FSDD: 300 isolated test files; 120 connected test utterances (607 words) + 30 dev | 200 LibriSpeech test-clean sentences (1347.8 s, 3739 words) | 20 test-clean sentences (383 words); 8 real-time replays; 5 live English sentences (53 words) | the same 20 sentences, clean and 20/10/5 dB white noise |
| Metrics | accuracy, mean latency per word, parameters; WER | WER after normalisation, p50/p90/p99 latency, RTF | `wer_stream`, `finish_p50`, `lag_p50`, `lag_p90`, RTF, first word | corpus WER, median wait |
| Script | `speech.run_classical_baseline` | `speech.asr_benchmark`, `speech.ctc_lm` | `speech.streaming_sim`, `asr_demo.replay`, `asr_demo.server` | `speech.limits_noise` |
| Rows | `gmm_isolated` 62, `ngram_lm` 30, `gmm_connected` 72, `gmm_beam` 56 | `asr` 12, `ctc_decoding` 40 | `asr_streaming` 15, `demo_replay` 60, `demo` 9 | `demo_replay` 240 |

- **Same data and same machine for every system of a comparison**, one configuration changed at a time, 1 run per
  configuration; every row carries `cfg_milestone` (set with `DSP_MILESTONE`) and the hardware.
- **Seeds**: 0 everywhere (data generation and splits of day 1, LibriSpeech sample, noise of the limits study).
- **Dev and test**: on day 1, β is tuned on 30 dev utterances and the WER is reported on the 120 others. On day 2,
  α and β were chosen on the same 200 sentences as the score, so 3.7 % is optimistic (D4, *Limits*).
- **Latency**: tail percentile p90 on day 2; on day 3 the wait after release (median) and the commit lag (p50 and
  p90) against word ends found by forced alignment; the model loading time is excluded.
- **Uncertainty**: with 300 files 1 error = 0.33 points, with 383 words 0.26 points; we call a difference
  significant only when the 95 % intervals do not overlap.

## Pareto analysis

**Day 1** (`results/figures/isolated_digits.png`, `connected_digits_lm.png`, `beam_search.png`).
- Front (accuracy ↑, latency ↓): S2M1 (95.7 %; 5.6 ms), S2M2 (97.3 %; 6.1 ms), S2M4 (99.0 %; 6.8 ms), S5M4 (99.7 %;
  11.6 ms). All 8-state models are dominated. **D1: S5M4**, the most accurate (also on telephone speech: 89.3 %
  against 79.3 % for S2M4), far below the 300 ms budget; S2M4 is within the noise (±1.1 points) with 2.4× fewer
  parameters.
- Language model: the trigram has the lowest perplexity (5.05 with 5,000 sentences), but the decoder keeps a bigram,
  which costs no extra state. Matched domain: 25.7 % → 9.4 % at 20 dB, 45.0 % → 18.6 % at 15 dB; mismatched domain
  with λ = 64: 1.7 % → 8.1 % clean. **D2: λ ≈ 16-32**, β tuned on dev.
- Beam pruning: on clean speech, Ω = 300 keeps 25.5 active states per frame instead of 52.6 with no search error;
  at 15 dB, Ω = 400 is needed (45.6 states). **D6: Ω = 400**, lossless in both conditions; with only 55 states,
  pruning saves no time in our implementation (8.2 ms per utterance exact, 9.4-11.9 ms pruned, two outliers aside).

**Day 2** (`results/figures/asr_bench.png`, `ctc_lm_wav2vec2-base-100h.png`), batch 1:

| Model | WER | p90 latency |
|---|---|---|
| facebook/wav2vec2-base-960h (CTC) | 3.32 % | 715 ms |
| UsefulSensors/moonshine-tiny | 3.61 % | 1155 ms |
| openai/whisper-tiny.en | 4.97 % | 1370 ms |
| openai/whisper-base.en | 3.72 % | 1742 ms |
| distil-whisper/distil-small.en | 3.85 % | 2877 ms |
| openai/whisper-small.en | 3.08 % | 7413 ms |

- Front = {wav2vec2-base-960h, whisper-small.en}; only wav2vec2 fits the 1000 ms budget, 9 words behind Whisper
  small (not significant). Batch 16 is slower per sentence on our CPU for every model, and without an attention mask
  wav2vec2 reads the padding as speech (24.5 %). **D3: wav2vec2-base-960h, batch 1.**
- On the deliberately weaker wav2vec2-base-100h: greedy 6.0 %, beam search without LM 6.2 % (search alone brings
  nothing), beam + 3-gram 3.7 % for ~8 ms per sentence; with α = 2 the LM overrides the acoustics (6.5-8.0 %).
  **D4: α = 0.5, β = 1, beam 10.**

**Day 3** (`results/figures/streaming_pareto.png`, `results/streaming.csv`, `results/pareto.yaml`).
- Front (WER ↓, `finish_p50` ↓) over 15 configurations: fastconformer (2.1 %; 0.205 s), our wav2vec2-960h + 3-gram
  with LocalAgreement-2 at a 2 s step (1.8 %; 0.267 s, but words are committed 2.9 s after being spoken), our
  zipformer + 1 s (9.1 %; 0.029 s). The other configurations under the budget (our ctc+3gram at a 1 s step, the plain
  zipformer at 25.3 %) are dominated.
- **D5: fastconformer**: the best WER within 0.25 s, and the fastest commits (lag p50 0.68 s, p90 0.87 s). 2.1 %
  against 1.8 % is 8 against 7 errors: not significant.
- The wait is the work left at release: offline wav2vec2 + 3-gram 37 ms + 43 ms per second of audio, re-decoding
  68 ms + 49 ms/s, fastconformer 206 ms + 0 ms/s (about 0.6 s of audio × RTF 0.35).
- **Prediction against measurement.** Predicted before the demo: first word ≈ 1.0 s after speech onset, wait ≈ 0.2 s
  and constant, 5-15 % WER on our voices. Measured: first word 1.05 s (replay) and 1.03 s (live); wait 205 ms in
  replay (182-224 ms for 2.7 to 12.8 s of audio) and 267 ms median live, still constant; 7.5 % WER live (4 errors
  in 53 words). The extra ~60 ms live is not explained by the model (205 ms in simulation and replay); replays of
  the same sentence on the cloudtop without the network also give 283 ms, which points to a slower CPU during the
  demo (RTF 0.40-0.50 against 0.35-0.39), not to the network.

## Pipeline

The deployed system is the live demo (`asr_demo/`) with the fastconformer backend:

1. **Browser**: push-to-talk button; the page sends the microphone audio as **100 ms chunks**.
2. **WebSocket → server** (`python -m asr_demo.server`, http://localhost:8000): each chunk goes to the backend
   session; the server times the first partial, the wait after release and the RTF, and logs a `demo` row.
3. **Streaming transducer** `reference/fastconformer-114M-int8` (114.2 M parameters, int8: 103 MB instead of
   ~457 MB): the encoder processes each chunk with 80 ms of look-ahead, the prediction network remembers the text
   already written, the joiner emits a word piece or "nothing yet". Its hypothesis only grows, so every word except
   the last one is committed at once (no LocalAgreement needed).
4. **Release**: the session is flushed with 0.5 s of silence, the final text is returned (median wait 0.205 s on
   the cloudtop) and the page displays it.

Our own backends (`my_backends.py`): the two wav2vec2 + 3-gram decoders, LocalAgreement-2 around each of them, and
the zipformer with 1 s of leading silence; they can be compared with the reference on the same recordings
(`python -m asr_demo.replay`).

## Limits

**Controlled limits study (D7)**: one factor, white noise, on the same 20 sentences (`results/figures/limits_noise.png`).

| System | clean | 20 dB | 10 dB | 5 dB |
|---|---|---|---|---|
| wav2vec2-base-960h, greedy | 3.7 % | 6.5 % | 17.8 % | 55.9 % |
| wav2vec2-base-960h + 3-gram | 2.3 % | 3.9 % | 14.6 % | 50.1 % |
| fastconformer (deployed) | 2.1 % | 2.9 % | 6.3 % | 9.9 % |

- Prediction written before running: every system degrades ✓; the 3-gram's gain grows with noise, only in absolute
  terms (5, 10, 12, 22 fewer errors) while it shrinks in relative terms (36 %, 40 %, 18 %, 10 %); the fastconformer
  degrades much less ✓. Unlike the digit bigram of day 1 (63 % fewer errors at 20 dB), a language model of open
  English cannot rescue very poor acoustics. The fastconformer's wait stays at ~200 ms in every condition.
- The deployment choice holds and gets stronger in noise. We tested white noise only.

**Other controlled observations**: noise on day 1 (S5M4: 99.7 % clean, 96.0 % reverberation, 89.3 % telephone,
75.7 % white noise at 10 dB, 63.7 % babble at 5 dB); LM domain mismatch (1.7 % → 8.1 %); request length on day 3
(constant wait for the transducer, +49 ms per second for re-decoding); first words of the small zipformer (25.3 % →
9.1 % with 1 s of leading silence).

**What our measurements do not prove**:
- Small samples: 20 sentences on day 3 and in D7, 5 live sentences; many WER differences are within the noise.
- Day 2 language-model weights were tuned on the test sentences (optimistic 3.7 %), and measured on the -100h model,
  not on the -960h of D3.
- One machine, CPU only: the cloudtop is not a laptop (the fastconformer waits 43 ms on the instructor's Mac, 205 ms
  on our cloudtop), no GPU tested, 1 run per configuration.
- English only: a French test sentence gives 100 % errors; our accents and microphones were tested on 5 sentences.
- Beam pruning (D6) was measured on a 55-state task, where it saves no time: its benefit at large vocabulary is
  argued, not measured.

## Reproducibility

- **Environment**: Python 3.12.16, torch 2.15.0; `pyproject.toml` + `uv.lock` (`uv sync`) or `requirements.txt`;
  extra day-2 packages (`pyctcdecode`, `kenlm`) as in `README.md`. Data and models are downloaded by
  `python scripts/fetch_data.py` (not committed).
- **Commands**: one per benchmark in `README.md` (*How to run*), with `DSP_MILESTONE` set to the milestone; the
  final study: `python -m speech.limits_noise --librispeech data/LibriSpeech`, then `--plot`.
- **Checks**: `pytest -m "d1 or d2 or d3 or stretch"` (35 public tests pass); `bash run_smoke.sh` reruns a small
  version of each day and of the limits study in under 10 minutes, writing only to `results/smoke/`.
- **Results**: `results/results.jsonl` (596 rows, all written by `log_record`), `results/figures/` (one or more
  Pareto plots per day, plus `beam_search.png` and `limits_noise.png`), `results/pareto.yaml` (main front: day 3).
- **Tags**: `d1`, `d2`, `d3`, `final`. The day-1 update of 30 November (beam pruning in `WordLoopDecoder`, silence
  row of `train_bigram`, the instructor's current tests) is on `main` after `d3`; exact Viterbi gives the same
  decodings as before (checked on 40 utterances).

## Contributions

- **Sofia ZABOUR** — Day 1, classical recogniser: GMM-HMM isolated digits, n-gram language models, connected digits
  with a bigram; decisions D1-D2; the slides; presents the classical part.
- **Reda HADDADI** — Day 2, neural models: model zoo benchmark (`bench_model`), CTC greedy decoding and 3-gram sweep
  (`greedy_ctc`, `sweep`); decisions D3-D4; presents the neural part.
- **Massinissa SMAIL** — Day 3, streaming: LocalAgreement-2, streaming clock and native streaming, our demo backends,
  streaming benchmark, replays and live demo; decision D5; final tag: beam pruning benchmark (D6), noise limits study
  (D7), this report; presents the streaming part and the demo.
