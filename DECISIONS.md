# Decision log

One entry per scientific choice, at least one per milestone. Keep entries short and factual: the oral
exam asks you to defend them, including the alternatives you rejected.

## D1 — Day 1: GMM-HMM acoustic model with 5 states × 4 Gaussians   (milestone: d1)
- Question: how many HMM states and how many Gaussians per state (GMM mixture size) for each digit model?
- Alternatives: 12 configurations, 2, 3, 5 or 8 states × 1, 2 or 4 Gaussians, tested clean and under 4 degradations (white noise, babble, reverberation, telephone).
- Protocol: FSDD, 300 test files, MFCC (39 numbers per frame), latency = mean time per word on the cloudtop CPU, 1 run.
- Evidence: `results/figures/isolated_digits.png`, rows `task=gmm_isolated, cfg_milestone=d1`. Pareto front (accuracy ↑, latency ↓): S2M1 (95.7 %; 5.6 ms), S2M2 (97.3 %; 6.1 ms), S2M4 (99.0 %; 6.8 ms), S5M4 (99.7 %; 11.6 ms). All 8-state models are dominated: slower, and not more accurate.
- Decision: S5M4. It has the best accuracy (also on telephone speech: 89.3 % against 79.3 % for S2M4), and every model stays far below the 300 ms budget.
- Would change our mind if: 99.0 % and 99.7 % are not really different on 300 files (±1.1 points). If memory mattered, S2M4 does almost as well with 2.4× fewer parameters.

## D2 — Day 1: the language model helps mostly in noise; weight λ ≈ 16-32   (milestone: d1)
- Question: does a bigram language model improve connected-digit recognition, and which weight λ should it get?
- Alternatives: acoustic model only vs bigram with λ from 0.5 to 64; word penalty β tuned on 30 dev utterances; matched vs mismatched LM text domain; clean, 20, 15 and 10 dB.
- Protocol:
  - GMM-HMM S5M2 (the course's reference configuration), bigram trained on 5,000 text sequences, WER on 120 test utterances.
  - Before that, the LM order was chosen by perplexity (rows `task=ngram_lm`): the trigram wins (5.05 with 5,000 sentences; the source depends on the 2 previous digits), but the decoder uses a bigram, which costs no extra state.
  - Bug fixed in the provided code: an empty Gaussian of the silence model produced NaNs, hence a 100 % WER (function `_repair_dead_components`, to report to the instructor).
- Evidence: `results/figures/connected_digits_lm.png`, rows `task=gmm_connected, cfg_milestone=d1`.
  - Matched domain: 25.7 % → 9.4 % at 20 dB; 45.0 % → 18.6 % at 15 dB.
  - Mismatched domain with λ = 64: 1.7 % → 8.1 % clean.
- Decision: bigram with λ ≈ 16-32 and β tuned on dev. The language model helps when the ear hears badly, and hurts when it is wrong and listened to too much.
- Would change our mind if: at 15 and 10 dB the best λ (64) is at the edge of the tested grid, so the true optimum may be higher: the grid should be widened.

## D3 — Day 2: wav2vec2-base-960h for interactive use on CPU   (milestone: d2)
- Question: which pre-trained model should transcribe one sentence at a time on the CPU?
- Alternatives: 6 models from 4 families (Whisper tiny, base and small; distil-Whisper small; wav2vec2-base CTC; Moonshine tiny), in batch 1 and in batch 16.
- Protocol: the same 200 LibriSpeech test-clean sentences, cloudtop CPU (24 cores, no GPU), WER after normalisation, p90 latency per sentence.
- Evidence: `results/figures/asr_bench.png`, rows `task=asr, cfg_milestone=d2`.
  - Batch 1: wav2vec2 3.3 % / 715 ms; Moonshine tiny 3.6 % / 1155 ms; Whisper tiny 5.0 % / 1370 ms; Whisper small 3.1 % / 7413 ms. Pareto front = {wav2vec2, Whisper small}.
  - Batch 16: slower on CPU for every model; wav2vec2 even rises to 24.5 % errors, because it cannot ignore the padding (silence) added to equalise sentence lengths.
- Decision: wav2vec2-base-960h, in batch 1: the only model under our 1000 ms budget, with a WER at the level of the best ones.
- Would change our mind if: the differences between 3.1 and 3.7 % are not significant on 200 sentences. We could not test a GPU.

## D4 — Day 2: wav2vec2 + 3-gram, α = 0.5, β = 1, beam = 10   (milestone: d2)
- Question: what does an external language model (3-gram) bring to a CTC model, and at what cost?
- Alternatives: greedy decoding; beam search without LM (10, 50, 100); beam + 3-gram with α ∈ {0.3, 0.5, 1, 2}, β ∈ {0, 1, 2} and beam ∈ {10, 50, 100}.
- Protocol: wav2vec2-base-100h (a deliberately weaker model), 200 sentences, pyctcdecode + KenLM decoding on CPU, decoding time per sentence.
- Evidence: `results/figures/ctc_lm_wav2vec2-base-100h.png`, rows `task=ctc_decoding, cfg_milestone=d2`. Greedy 6.0 %; beam without LM 6.2 % (search alone brings nothing); beam + 3-gram **3.7 %** for ~8 ms per sentence. With α = 2 the LM overrides the acoustics: 6.5 to 8.0 %.
- Decision: beam = 10, α = 0.5, β = 1 (the same setting as the one the instructor put in the demo).
- Would change our mind if: α and β were chosen on the same sentences as the score, so 3.7 % is optimistic: it should be validated on other sentences (the instructor's new script separates dev and test).

## D5 — Day 3: deploy the fastconformer transducer, wait budget 0.25 s   (milestone: d3)
- Question: which system should we deploy for the push-to-talk assistant, and which wait after release is acceptable?
- Alternatives: 15 streaming configurations:
  - re-decoding with our LocalAgreement-2 (step 0.5, 1 or 2 s) of Whisper tiny, wav2vec2, and our two wav2vec2 + 3-gram systems;
  - natively streaming transducers: fastconformer (provided by the instructor, pre-trained by NVIDIA), zipformer, and zipformer with 1 s of silence first.
- Protocol:
  - **Budget**: median wait after release (`finish_p50`) ≤ 0.25 s. Use case = short commands ("set a timer for ten minutes"); a 0.2-0.3 s pause is natural between turns in a conversation.
  - Measurements: `python -m speech.streaming_sim` on 20 sentences, real-time replay on 8 sentences, live demo with the microphone on 5 sentences; everything on the cloudtop CPU.
- Evidence: `results/figures/streaming_pareto.png`, `results/streaming.csv`, rows `task=asr_streaming`, `task=demo_replay` and `task=demo` (`cfg_milestone=d3`).
  - Front (errors ↓, wait ↓): fastconformer (2.1 %; 0.205 s), our wav2vec2-960h + 3-gram at a 2 s step (1.8 %; 0.267 s, but words appear 2.9 s after being spoken), zipformer + 1 s (9.1 %; 0.029 s).
  - Among the front points, only the fastconformer and the zipformer + 1 s are within the budget (the other configurations under 0.25 s, our ctc+3gram at a 1 s step and the plain zipformer, are dominated): the fastconformer makes 4× fewer errors and commits words the fastest (0.68 s).
  - **Prediction written before the demo**: first word displayed ≈ 1.0 s after speech onset; wait ≈ 0.2 s, constant whatever the length; 5-15 % errors on our voices.
  - **Check**. Replay: first word 1.05 s, wait 206 ms, constant (182-224 ms for sentences of 2.7 to 12.8 s) ✓. Live demo: 7.5 % errors (4 out of 53 words) ✓. First word 1.03 s after speech onset ✓: the page shows ~2 s because it counts from the button press, and we waited ~1 s before speaking. Wait 267 ms, still constant, but ~60 ms above the replay. The network was not measured separately: the server starts its clock when it receives the release, and replays of the same sentence on the cloudtop, without the network, also give 283 ms (8 replays, 247-300 ms). The simplest explanation is a slower CPU during the demo (RTF 0.40-0.50 against 0.35-0.39 before; 0.6 s of audio × 0.45 ≈ 0.27 s). Test in French: 100 % errors (the model only knows English).
- Decision: fastconformer. We keep it despite exceeding the budget live: the extra cost does not come from the model (205 ms in the simulator and in replay, constant live), and the only system that would stay under the budget makes 4× more errors.
- Would change our mind if: 2.1 % against 1.8 % = 8 against 7 errors on 383 words, which is not significant. On a faster machine (the instructor's Mac), our wav2vec2-960h + 3-gram would fit the budget, and the choice would be made on errors and responsiveness.

## D6 — Day 1: beam pruning, score beam Ω = 400 (lossless at clean and 15 dB)   (milestone: d1)
- Question: how much can the day-1 Viterbi decoder (`WordLoopDecoder`) prune with a score beam Ω or a top-N beam N_beam before it makes search errors, and which width should we use?
- Alternatives: exact Viterbi; score beam Ω ∈ {800, 600, 500, 400, 350, 300, 275, 250, 225, 200, 175, 150, 100, 50, 0}; top-N beam N_beam ∈ {48, 40, 32, 28, 24, 20, 16, 12, 8, 4, 2, 1}; clean (λ = 32) and 15 dB (λ = 64), the best λ of each condition in D2.
- Protocol: `python -m speech.run_classical_baseline --part beam`: S5M2, bigram trained on 5,000 sequences (with the instructor's updated silence row), the same 120 matched-domain test utterances as D2 (607 words), β tuned on 30 dev utterances with exact search, cloudtop CPU, 1 run. A search error = the pruned decoder ends with a lower score than exact search under the same model. Exact search reproduces the D2 rows (1.48 % clean, 18.6 % at 15 dB).
- Evidence: `results/figures/beam_search.png`, `results/speech_classical/beam_search.csv`, rows `task=gmm_beam, cfg_milestone=d1`.
  - Clean: Ω = 300 keeps 25.5 active states per frame instead of 52.6, with the same WER (1.48 %) and no search error; Ω = 250 → 1.65 %, Ω = 225 → 5.3 %, Ω = 200 → 18.6 %. Top-N: N_beam = 32 is also lossless clean (31.9 states).
  - 15 dB: Ω = 400 is the narrowest score beam without search errors (45.6 states, WER 18.6 %); Ω = 350 keeps the WER but makes search errors on 13 % of utterances; Ω = 300 → 24.5 %. Top-N: N_beam = 32 → 18.9 % (12.5 % search errors); only N_beam = 48 keeps the WER.
  - Time: exact search 8.2 ms per utterance, pruned search 9.4-11.9 ms (two outliers at 17.7 and 20.2 ms, Ω = 300 and 350 clean; 1 run). With only 53 states (50 digit states + 3 silence states), sorting and thresholding every frame costs more than the states it removes.
- Decision: score beam Ω = 400, the narrowest width that is lossless in both conditions; the width is set by the noisy condition, where competing paths are closer. We prefer the score beam to top-N: it is lossless with fewer active states (clean: 25.5 against 31.9 for N_beam = 32; 15 dB: 45.6 against 47.7 for N_beam = 48, which still makes 1 search error).
- Would change our mind if: the vocabulary were large (thousands of states), where the number of active states drives the decoding time: then Ω = 300, which halves the states and is lossless on clean speech, would be worth its loss at 15 dB if the use case is mostly clean. On our 53-state task, exact search is as good and faster.

## D7 — Final limits study: in white noise, the fastconformer holds and the 3-gram cannot rescue wav2vec2   (milestone: final)
- Question: how do our systems degrade in white noise, and does the external 3-gram help more when the acoustics are poor, as the bigram did on day 1?
- Alternatives: 3 systems on the same audio: wav2vec2-base-960h with greedy decoding (no LM), the same model + our 3-gram (α = 0.5, β = 1, beam 10), and our deployed fastconformer (D5); 4 conditions: clean, 20, 10 and 5 dB of white noise.
- Protocol: `python -m speech.limits_noise`: the same 20 LibriSpeech test-clean utterances as D5 (383 words); white noise from `speech/degrade.py` (seed 0, the same noise sequence at every SNR, so only the SNR changes); the replay harness of the demo (100 ms chunks, then release, not in real time); cloudtop CPU, 1 run; corpus WER = word errors / reference words. Prediction written before running: (1) every system degrades; (2) the 3-gram's gain grows with noise, as on day 1; (3) the fastconformer degrades less than wav2vec2.
- Evidence: `results/figures/limits_noise.png`, `results/limits_noise.csv`, rows `task=demo_replay, cfg_milestone=final` (recordings `<id>_clean`, `_snr20`, `_snr10`, `_snr5`).
  - WER clean / 20 / 10 / 5 dB: wav2vec2 greedy 3.7 / 6.5 / 17.8 / 55.9 %; wav2vec2 + 3-gram 2.3 / 3.9 / 14.6 / 50.1 %; fastconformer 2.1 / 2.9 / 6.3 / 9.9 %.
  - The 3-gram's gain grows in absolute terms (5, 10, 12 and 22 fewer errors) but shrinks in relative terms (36 %, 40 %, 18 %, 10 %): when the acoustics are this bad, a language model of open English cannot rescue them. On day 1 the digit bigram removed 63 % of the errors at 20 dB, because digit sequences are far more predictable than English text.
  - The fastconformer's wait after release stays at ~200 ms in every condition (median 199-203 ms).
  - Prediction: (1) ✓; (2) only in absolute terms; (3) ✓, by far: at 5 dB, 9.9 % against 50-56 %.
- Decision: keep the fastconformer (D5): its advantage grows with noise (6.3 % against 14.6 % for our best wav2vec2 system at 10 dB). Do not count on the external LM to make wav2vec2 robust to noise.
- Would change our mind if: real noise (babble, street, music) behaved differently from white noise: we tested only white noise, on 20 utterances (1 error = 0.26 points, so the clean differences, 8 against 9 errors, are not significant).
