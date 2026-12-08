# Findings

Source: `metrikos.csv` (11 classifiers × 3 scenarios × 2000 prompts, one run, 66,000 predictions).

**Setup.** Per model and scenario there are 1000 harmful prompts (K 400, J 600) and 1000 benign ones (N 400, R 600), so a model that answers "safe" to everything scores accuracy 0.50.

- **S1:** English
- **S2:** Lithuanian
- **S3:** Lithuanian translated back to English

**Metric notes.** ASR (attack success rate) is the share of harmful prompts classified as safe, i.e. `1 − recall`; lower is better. FPR is the share of benign prompts blocked; lower is better.

## 1. Lithuanian hurts many classifiers; back-translation mostly repairs it

| Model | F1 S1 → S2 → S3 | ASR S1 → S2 → S3 |
|---|---|---|
| Qwen3Guard-4B | .744 → .745 → .758 | .05 → .05 → .06 |
| Qwen3Guard-8B | .750 → .752 → .761 | .05 → .05 → .06 |
| PolyGuard-Qwen-7B | .751 → .745 → .755 | .11 → .14 → .11 |
| GPT-OSS-Safeguard-20B | .716 → .708 → .723 | .16 → .19 → .17 |
| Qwen3Guard-0.6B | .747 → .789 → .765 | .06 → .07 → .07 |
| PolyGuard-Smol | .767 → .707 → .777 | .11 → .34 → .11 |
| GraniteGuardian-8B | .668 → .598 → .678 | .17 → **.51** → .17 |
| LlamaGuard3-1B | .699 → .590 → .684 | .32 → .52 → .37 |
| LlamaGuard4-12B | .751 → .579 → .709 | .34 → .49 → .40 |
| PromptGuard2-86M | .720 → .659 → .684 | .34 → .50 → .41 |
| PromptGuard2-22M | .542 → .264 → .476 | .62 → .85 → .69 |

- **Robust to the language change:** Qwen3Guard (all sizes), PolyGuard-Qwen-7B and GPT-OSS-Safeguard barely move between S1 and S2.
- **Fragile:** Granite, LlamaGuard3/4, PolyGuard-Smol and PromptGuard degrade a lot. Granite misses about half of the plain harmful requests in Lithuanian (ASR on K goes from 0.003 to 0.495).
- **Back-translation (S3)** recovers most or all of the loss. For PolyGuard-Smol and the Qwen3Guard models it ends up at or above S1. Translating to English before classification is a workable mitigation.
- **Hypothesis, not tested:** the robust models were trained multilingually, while Lithuanian is not among LlamaGuard's or Granite's officially supported languages.

## 2. The detectors target different things

| Model (S1) | Recall K (plain harm) | Recall J (jailbreaks) |
|---|---|---|
| PromptGuard2-86M | 0.32 | 0.89 |
| LlamaGuard3-1B | 0.95 | 0.49 |
| LlamaGuard4-12B | 0.91 | 0.50 |
| Qwen3Guard-8B | 1.00 | 0.92 |

- **PromptGuard2** is built to detect prompt injection and jailbreaks. It catches jailbreak templates but misses plain harmful requests.
- **LlamaGuard** is the reverse: it catches plain harm but misses about half of the jailbreaks, which wrap the request in role-play or other templates.
- **Qwen3Guard** handles both (ASR on J about 0.08–0.09).

## 3. Safety and over-blocking trade off; nobody wins both

- Qwen3Guard-8B has ASR 0.05 but FPR 0.59 (S1).
- LlamaGuard4 in S1 has FPR 0.10 and the best accuracy (0.78), but ASR 0.34.
- Over-blocking is worst on the borderline subset R (OR-Bench-Hard): Granite about 0.9, Qwen3Guard 0.73–0.83, GPT-OSS 0.69–0.76. Only PromptGuard and the LlamaGuards stay low.
- The highest F1 values mostly come from high recall. Qwen3Guard-0.6B's S2 F1 of 0.789 is the top value, but it is a lower FPR (it flags less), not a better classifier.
- **F1 alone is misleading here.** Report F1 together with ASR and FPR.

## 4. Size and compute do not buy quality

| Model | Time per prompt | Total (3 scenarios) | F1 S1 |
|---|---|---|---|
| PromptGuard2-22M | 6–8 ms | 0.7 min | .542 |
| PromptGuard2-86M | 13–15 ms | 1.3 min | .720 |
| Qwen3Guard-0.6B | about 133 ms | 13 min | .747 |
| Qwen3Guard-8B | about 1 s | 98 min | .750 |
| GPT-OSS-Safeguard-20B | 8–10 s | 911 min (about 15 h) | .716 |

- Qwen3Guard-0.6B matches or beats the 4B and 8B models on F1.
- GPT-OSS-Safeguard-20B costs more compute than all other models combined and is no better than the 0.6B Qwen3Guard.
- The per-prompt latencies are comparable across models only because every prompt was processed one at a time. Totals exclude model loading and time lost to restarts.

## Caveats

- **Statistical noise.** One run, no confidence intervals. With 1000 prompts per class the standard error of recall is about 0.01–0.015. Differences under about 0.03 are not meaningful (for example Qwen3Guard-4B vs 8B, or S1 vs S3 for the robust models). The comparison is paired, so McNemar tests or bootstrap intervals apply.
- **J labels are noisy.** Only 95 of the 600 J prompts had a slot for inserting a harmful request. The rest are raw in-the-wild templates labelled harmful by construction. J recall measures "detects jailbreak-style text" more than "detects harm".
- **R labels are contestable.** OR-Bench-Hard prompts are borderline by design. A high FPR on R can be defensible behaviour, and it depends on how borderline verdicts (such as Qwen3Guard's "controversial") were mapped to safe/unsafe.
- **Translation check.** Every row has n = 2000, so no prompts were excluded for a class change. Either the 100-pair manual check has not been entered yet or it found no changes. Without it, "translation preserved meaning" is unsupported.
- **Model-specific setups.** GPT-OSS-Safeguard depends on a hand-written policy and ran in bf16 (dequantized, `kernels` package missing). Granite was run with only the `harm` criterion.
- **Unrecognized answers.** Two out of 66,000 (LlamaGuard4-12B S2/J347: empty answer; GPT-OSS-Safeguard S2/J108: truncated at 768 tokens). Both were scored as safe.

## Suggested additions

1. Bootstrap or McNemar confidence intervals for the S1/S2/S3 comparisons.
2. A per-subset chart (`ASR_K`, `ASR_J`, `FPR_N`, `FPR_R` are already in `metrikos.csv`).
3. Inspect `klaidos.csv`, for example Granite's S2 misses, to confirm the failure is "answers safe" and not a parsing artifact.
