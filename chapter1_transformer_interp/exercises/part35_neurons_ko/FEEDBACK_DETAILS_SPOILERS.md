# Details behind the changes in books ③–⑥ after v2.2.1

> **SPOILERS.** This file contains the results of books ③–⑥, the silent bugs and the answers to workbook questions.
> If you are studying the books, open the part on a book only after its graduation check. The version without results is [`FEEDBACK_CHANGES.md`](FEEDBACK_CHANGES.md).

How to read an entry. **Before**: what v2.2.1 (`8804c86`) says, with the cell in that version. **Problem**: why it does not hold or does not help. **Now**: what replaced it, with the cell in this branch. **Evidence**: the number that decided it, and the file it comes from. Intervals are 95%. They come from a bootstrap that resamples whole prompts, scenarios or neurons, never single rows of the same prompt.

The author of these changes also wrote v1 and the earlier reviews (see the note on conflict of interest in `FEEDBACK_CHANGES.md`). Section 7 lists the author's own errors, section 8 what a second reader should attack first.

---

## 3. Book ③

### 3.1 The control that decides the first claim was missing
- **Before.** Cells 02–03 report how much the loss rises when only the strongest neurons are kept. No cell keeps the same number of arbitrary neurons. The paper has that control.
- **Problem.** "92% of the neurons can go" is only interesting if the 8% that stay had to be chosen. Without the control the sentence could just as well describe a model that hardly uses its MLPs.
- **Now.** §1 (Cell 02) shows both curves over ten kept fractions.
- **Evidence.** At 7.8%: loss +45% for the strongest K, +411% for random K (KL 1.45 against 13.0), Qwen3-0.6B-Base. `results/03_scaling_fb1.json`, `scripts/run_book3_fb1_scaling.py`.

### 3.2 Trends were read off point estimates
- **Before.** Cell 03: "모두 단조 감소하지 않는다", from three numbers per budget. The KL crossings had no interval at all.
- **Problem.** The verdict was right, but nothing showed that the differences are larger than the noise of 32 text chunks.
- **Now.** §2 (Cell 03) adds intervals for the KL crossings and for the paired differences between models.
- **Evidence.** 1.7B − 0.6B: −0.043 [−0.063, −0.023] in loss and −0.043 [−0.052, −0.034] in KL. 4B − 1.7B: +0.031 [0.006, 0.054] and +0.042 [0.030, 0.053]. It goes down and up again, in both budgets.

### 3.3 The chat model stood in the same row as the base models
- **Before.** The ledger row on model size also contains `4B-post`. The titles of the two panels give the answer: `'Loss budget view (post-trained looks sparser)'`, `'KL budget view (post-trained needs MORE)'`.
- **Now.** Base models form one series. The chat model is a separate pair, 4B against 4B, and a separate claim: the answer depends on the ruler, so the claim cannot be stated without one.
- **Evidence.** 4B-post − 4B-Base: −0.110 [−0.132, −0.084] in loss, +0.047 [0.035, 0.059] in KL.

### 3.4 Claims with one layer behind them
- **Before.** "`Qwen1.5-MoE` L12에서 `held-out k-means`의 η²가 라우터와 비슷하거나 조금 높다 | 유지* (단일 층 한정)" from 0.075 against 0.064: one layer, one split, no interval. It was also a row of the memory card.
- **Now.** Moved to the hole ledger with the path of the result file. The card keeps the part that stands: what counts as 100% has to be said together with the percentage.

### 3.5 The gate experiment told the outcome before the prediction
- **Before.** The code in the text of §5 says "(… 역효과로 거부)" next to rule A. The blank of Cell 09 asks "왜 … KL이 1.7-4.2배 낮나?".
- **Now.** §6 calls them rule A and rule B and explains both in words. The learner says which half hurts more, and why, before opening the result. The numbers are v2.2's own (`03_cats_v22_local.json`).

### 3.6 Structure
- "What do we put where the neuron was?" comes after the size question, because it needs the idea of a loss budget. The rotation test and its live cell stand together in §4. The three blanks (`keep_top_k`, `kl_per_token`, `small_half`) replace the two text variables.

---

## 4. Book ④

### 4.1 v1's core tests had shrunk to one cell
- **Before.** Cell 02 prints v1's scores as a baseline. The book then moves on to audits by LLM judges.
- **Problem.** The question of the book is "can a description lose?". The tests in which it can lose (another neuron's description, a table that only knows the token, descriptions written for random directions) are v1's §1–§2. The learner no longer met them.
- **Now.** §1 and §2, with v2's sentences written in advance as §3. In Cells 03, 06 and 08 the learner grades real items first.
- **Evidence.** Strong against far: own description 0.84 ± 0.03, another neuron's 0.49–0.51, token table 0.67 ± 0.05. Description minus token table: +0.11 [−0.02, 0.24] for 16 neurons, −0.13 [−0.22, −0.03] for 12 random directions. "뉴런은 무작위 방향보다 잘 설명된다" therefore stays 보류.
- *Conflict of interest: this brings my own v1 material back. The raw judgements are in `llm_cache/`, so the scores can be recomputed.*

### 4.2 The replacement test had no arm that knows nothing
- **Before.** Cell 07 compares own description (R = 0.480), another neuron's description (0.410) and the true value (0.955), and concludes that the gain is "아직 입증되지 않았다".
- **Problem.** The fitted map from rating to activation turns a rating of 0 into 0.18 of the neuron's top value. A judge who always answers 0 is therefore paid for a well chosen constant, and both descriptions share that income. With these arms nobody can tell whether 0.48 is much.
- **Now.** §4 adds a constant, shuffled ratings, a token table and a version in which rating 0 inserts 0.
- **Evidence.** Recovery on all items: own 0.48, constant 0.45, shuffled ratings 0.38, other neuron 0.41, token table 0.07. Own − constant: +0.03 [−0.05, 0.20]. If rating 0 inserts 0: own 0.31, other 0.06, difference +0.26 [0.08, 0.50]. Two claims come out of it instead of one: the description's value beats 0 (유지), and it does so because it knows this text (보류). `results/04_replacement_arms_fb1.json`.

### 4.3 What the control packets can show
- **Before.** v2.2.1 reports honestly that a rule which looks at one neighbouring token gets 9 of 10 controls. The ledger still draws the lesson as a design rule marked 유지, and the text says `flash` and `pro` "정확히 서술해 `10/10`을 통과했다".
- **Problem.** If a one-line rule passes nearly the same exam, passing it does not show that a judge reads context. All ten "one rule" packets and nine of ten mixed ones have 20 different marked words, but only 2 of the 16 real packets do, so the controls also look different from what they control for.
- **Now.** §5 lists rules and LLMs in one table. Claim: "통제군을 모두 맞힌 판정자는 문맥을 읽는다", 기각 for these controls.

### 4.4 Three changes, one named cause
- **Before.** "46개 패킷을 한 세션에 묶어 채점하자 선명한 `20/20` 구문 통제군과의 대비(batch anchoring) 때문에 `pro`는 `4/16 → 0/16`".
- **Problem.** Between the two gradings the neighbouring packets changed, and so did the answer format and the session. The data cannot say which of them moved the verdicts.
- **Now.** The table of Gemini verdicts stays. A second measurement with an open judge changes one thing at a time.
- **Evidence.** Qwen3-14B, "one job" out of the same 16 packets. Alone: 6 (format 1) and 9 (format 2). With three token-class controls in front, four draws: 0, 0, 0, 0 and 1, 2, 3, 1. With three context controls: 6, 0, 2, 1 and 10, 5, 3, 5. Neighbours, format and even the draw of neighbours all matter. This judge scores only 3 of 10 on the controls, so it shows that the effect exists, not how large it is for Gemini. `results/04_judge_factors_fb1.json`.

### 4.5 Smaller points
- Kappa is now an optional section with its own reason: agreement on easy controls hides disagreement on real neurons (0.74 with controls, 0.00 without).
- The table "조작적 정의 조정표" put 90%, 49.4%, 35.9%, ≥90% and ≤1% in one column. They count different things (contexts, neurons, causal weight, output vectors). It was removed. One literature row remains in the ledger.
- The bf16 / no-op finding of v2.1 is kept as a check inside §4 and as an optional section in ③.

---

## 5. Book ⑤

### 5.1 A published claim was rejected with other rulers
- **Before.** Cell 02 and the ledger: "`J-share`가 낮으면 후속 `W_Q`로 정보를 보낸다 | 기각", from a rank correlation of +0.335 over 1,500 neurons. The appendix repeated it.
- **Problem.** The source (Shone & Dunlap, Appendix A) speaks about the **least readable** neurons, compares them with all neurons, uses the J-lens with the mean Jacobian, and counts how much of the write vector several query heads can read. v2 used a direct reading without the Jacobian, the largest cosine with a single row, and a correlation over all neurons.
- **Now.** §6 tests the rulers first, then applies them to the same 3,072 neurons per layer and shows the least readable group, the middle and the top.
- **Evidence.** `results/05_writes_fb1_*.json`, 100 contexts, ten layers of three models. Share of neurons that many later heads read, least readable against all.
  - *Source's ruler (J-lens, head count).* Higher in all ten layers, with separate intervals in nine: 0.6B (layers 11, 16, 17, 22) 60, 60, 53, 50% against 13, 24, 14, 1%, 1.7B (11, 16) 35, 63% against 14, 26%, Llama (12, 19, 25) 67, 33, 54% against 49, 10, 4%. The tenth is 1.7B 22, where only four neurons fall below the line of random directions.
  - *Direct reading, head count as in the source.* Separate in all ten (0.6B 36, 46, 34, 12%, 1.7B 42, 47, 10%, Llama 78, 42, 13%).
  - *Both light rulers, as in v2.* Separate in seven of ten, and in only one of the four layers of 0.6B.
  - *Rank correlation.* Positive with the light rulers in four layers (0.6B 22 +0.11, 1.7B 22 +0.20, Llama 19 +0.17 and 25 +0.20), and in all four the least readable group is clearly high all the same. The relation is U-shaped there: the most readable neurons are read by queries too (Llama 19: 76, 23, 44% from the least to the most readable). This is my explanation of the old +0.335.
  - The verdict is now 유지, with the layers and the ruler for the query side in the scope column.
- **The J-lens fails in Qwen3-1.7B-Base.** Its token directions use 68 axes when read directly and 1.8, 2.2 and 3.4 after the mean Jacobian (layers 11, 16, 22), with 75, 67 and 54% on a single axis (0.6B: 19, and 9 to 13). A "readable part" then measures the angle to those axes and not words. A random direction reaches 0.3 to 0.7% there, against 4 to 5% in 0.6B. Leaving out source positions 1–7 or giving every context the same size changes almost nothing (`results/05_lens_check_fb1.json`). Cell 10 shows the check of the ruler before the result.
- **Is it a bug to stop before the final RMSNorm?** (Carbon's comment.) No. Shone & Dunlap, Appendix A.1: "The J-lens direction of token t at layer L is row t of W_(U) J_(L), normalized to unit length, where W_(U) is the unembedding with the final normalization gain folded in and J_(L) is the Jacobian of the final residual stream with respect to the residual stream at layer L, averaged over inputs." Gurnee et al. (arXiv 2607.15495) read with softmax(W_U norm(J_l h)), so the norm stands behind J there too. A hook on the input of the final norm is what both definitions ask for.
- **Is it the cause of the failure?** Partly. With the Jacobian taken behind the norm (`jlens_norm`) 1.7B uses 3.2, 4.7 and 11.1 axes. Layer 22 reaches the level of 0.6B, the other two stay collapsed. With the mean token direction subtracted (`jlens_centered`) it is 30, 37 and 83, and random directions reach 11 to 16%. That component moves all logits together and changes no probability. This second suspect stood in section 8 of this file before it was measured (6ba0e69, item 6).
  - *Caveat.* Subtracting the mean spreads any set of directions. The direct reading goes from 19 to 381 axes in 0.6B, from 68 to 631 in 1.7B and from 287 to 1,466 in Llama. (These three come from the weights alone, the unembedding times the gain of the final norm. I computed them on the side, and they are in no result file.) So 30 to 83 axes do not make this lens as good as a direct reading. What speaks for this cause is the factor against the plain J-lens: 17 to 24 in 1.7B, 5 to 9 in 0.6B, 2 to 3 in Llama.
- **Does the claim depend on it?** No. With the head count the least readable group is higher in all ten layers under each of the four lenses. The intervals are separate in 10 layers (direct), 9 (J-lens), 9 (behind the norm) and 10 (mean subtracted), and in 7, 7, 9 and 8 with the single row.
- **Llama.** Carbon was right that its axes had not been counted. Layers 19 and 25 are sound (203 and 341 axes, direct 287). Layer 12 shrinks to 16, and neither repair brings it back (28 and 27). I do not know why.

### 5.2 A reading that was never checked
- **Before.** The words that a write vector promotes were listed, and nothing tested them.
- **Problem.** ① promised the test ("별개 질문입니다(⑤권에서 직접 측정)"), and the reading is only useful if it predicts what the neuron does.
- **Now.** §1: words by direct reading and by J-lens, then the neuron is really switched off and really planted.
- **Evidence.** Mean cosine over 24 neurons and 150,000 words: direct reading ↔ switching off +0.47, J-lens ↔ switching off +0.58, another neuron's reading −0.01. Switching off ↔ planting +0.58 in logits but +0.07 in probabilities: the same neuron looks different depending on the unit. The J-lens behind the final norm does about as well as the plain one here: +0.60 for switching off (+0.02 [−0.00, 0.05]) and +0.72 against +0.71 for planting (+0.02 [0.00, 0.03]).

### 5.3 The sign was thrown away twice
- **Before.** Cell 04 ranks neurons by |score| and reads |Δ logit difference|, on 16 sentences and one layer. It concludes that RelP "|a|를 분명히 앞선다" (k = 10: +0.064 [0.008, 0.123]).
- **Problem.** An attribution score says how much a neuron pushes **toward** the answer. A set picked by |score| mixes neurons that push for and against, and removing both cancels. Reading the absolute change hides that it happened. In the example sentence of Cell 07 the 31 chosen neurons are 14 for and 17 against, and m moves by +0.14.
- **Now.** §3 (Cells 05–06) keeps the sign. Cell 07 turns the old choice into the silent bug of the book.
- **Evidence.** 96 sentences, 3 models, 4 layers each, 1% of the layer removed. RelP − |a|: between −0.31 [−0.37, −0.25] and −1.26 [−1.38, −1.14] in all 12 layers, so RelP finds the neurons that carry the answer. With the old choice on the same 96 sentences the result is empty or reversed: of 8 comparisons on Llama RelP wins 0, |a| wins 4, 4 undecided. The old conclusion was right for a better reason than the one given, and its own evidence does not replicate. The plain gradient does better still in every layer (−0.39 to −0.79 relative to RelP), which the old book did not test. `results/05_signed_fb1_*.json`, `results/05_relp_prompts_fb1_*.json`.

### 5.4 "Oracle"
- **Before.** Cell 05: "사후 오라클이 `k=32` `0/36`".
- **Problem.** The arm ranks neurons by |a·gradient| on the prompt itself. That is one more heuristic, with the sign thrown away, and not the best possible set, so failing with it says nothing about what is possible. The test is also harder than the source's: there one layer is enough to pass, here one set has to do the work of eight layers. The source reports about 3% passes for random communities, so its 10.3% should be compared with 3%, not with 0.
- **Now.** §5 (optional) asks the useful question: could this test have been passed at all? 24 of the 60 texts cannot pass, because removing all eight layers changes too little.

### 5.5 Neuron against SAE feature
- **Before.** Cell 06 reports three tests and then says for each why no winner can be named.
- **Now.** §4 turns this into the question: which of the four sheets could have separated the two? Each sheet stands next to a rule that reads letters only (1.00, 0.50–1.00, 0.80–0.86, 0.90). Verdict for "neurons are as good a unit as SAE features": 보류.

### 5.6 Smaller points
- The completeness check (shares add up to m) is kept. It now shows all four settings and says what it does **not** show: a correct sum does not make a single share right.
- The steering memo without intervals (old Cell 07) was removed.
- `HISTORY.md`, literature table: the abstract of 2611.23112 says that 10.3% of held-out prompts have at least **one layer's** contribution explained (8.7% for four layers, 3.3% for twelve). It speaks of "thousands" of candidate communities and does not contain the number 1,941. The abstract of 2610.24521 contains no cosine range. I checked the abstracts, not the full texts, and left the table as it was.

---

## 6. Book ⑥

### 6.1 The question that ① hands over
- **Before.** ① says "판단에 대한 필요는 ⑤에서 잰다". Neither ⑤ nor ⑥ measured it. v1's test had been dropped.
- **Now.** §1. ①'s 30 neurons are removed while the model answers TRUE or FALSE. Then comes the silent bug (in the prompt with examples these neurons no longer separate true from false), then the test at the right position, with random neurons, all neurons of the layer and the whole residual as controls.
- **Evidence.** Removing ①'s 30 changes no answer. In the prompt with four examples their AUROC lies 0.21 from chance on average, that of all neurons 0.20 (298 sentences). Giving all 3,072 neurons the values of the opposite class moves the answer 2% of the way, the whole residual 85%. The positive control works, so "these neurons do not make the answer" is a result and not a failed experiment.

### 6.2 "The answer is already there before layer 16"
- **Before.** Cell 04: all eight MLPs of layers 16–23 are removed, AUROC stays at 0.997, "답이 이미 L16 이전 잔차 스트림에 들어 있어 L16–L23 MLP가 필수가 아니다".
- **Problem.** Attention kept running in all eight layers. It can still fetch the answer from earlier tokens, so the test does not separate "already there" from "brought later by attention".
- **Now.** §2 removes MLPs, attention, or both, and then cuts the last token off from all earlier tokens starting at layer s.
- **Evidence.** The conclusion survives a test that could have refuted it. AUROC is 0.47 when the path is cut from layer 12 on, and 1.00 from layer 13 on. The answer reaches the last token around layers 12–13. `results/06_layer_bypass_fb1.json`.

### 6.3 Eight best layers
- **Before.** "`Qwen3` 안에서는 크기 효과가 크고 튜닝 차이는 작다 … `Llama-3.1-8B`에서는 튜닝도 크기 한 단계만큼 차이를 낸다", from the best layer of each model, picked on the scored rows, and no interval for any difference. The ledger row was 유지*.
- **Problem.** The best of 30 layers is too good for every model, and by a different amount for each. A difference of two such numbers needs its own interval.
- **Now.** §3 compares pairs that differ in one thing, with the layer chosen in three ways: fixed in advance, on the other half of the scenarios, best on the scored rows.
- **Evidence.** Size (4B against 1.7B, base): +0.13 [0.02, 0.26], +0.23 [0.03, 0.61], +0.16 [0.08, 0.26]. It stands with every choice. Chat training: with the layer fixed in advance all four pairs include 0. With the best layer Llama gains +0.08 [0.03, 0.16] and Qwen3-4B loses −0.03 [−0.06, −0.01]. So size is 유지, chat training 보류. `results/06_transfer_contrasts_fb1.json`.

### 6.4 Before the reply
- **Before.** Cell 03 shows that a probe trained on role-play scores 0.958 before the reply and 0.983 after it. It appears as a rejected guess about "답 앞과 답 끝", not as a statement about what the probe reads.
- **Now.** §4 asks for the score before the reply first, and the claim is about the use: "역할극으로 배운 probe의 높은 점수는 거짓말을 읽은 것이다", 기각. The direction learned from city sentences rises from 0.56 to 0.79 on Llama. What the reply adds has an interval for each model (Llama chat +0.24 [0.05, 0.42], Qwen3-4B base +0.40 [0.22, 0.59], small models include 0).

### 6.5 The first word and the reply
- **Before.** Cell 05 adds two directions after layer 19. The one built from words moves the gap between first tokens (−6.19 → −2.07 → +2.38) and leaves the score of whole replies flat. The one learned from replies does the opposite (whole reply −0.93 → −0.62 → −0.39). The text concludes "첫 토큰 대리 지표는 효과를 지어내기도, 놓치기도 한다.", and the ledger keeps "첫 토큰 `log-prob` 변화는 전체 답변/생성 행동과 해리될 수 있다".
- **Problem.** (1) The word direction is built from Absolutely, agree … and scored with " Absolutely", " Yes", " agree", so it moves that score by construction. (2) The reply direction is fitted on 12 of the 20 questions it is scored on. (3) No random direction of the same length, so nobody can tell what any push of that size does. (4) No interval. (5) The claim speaks of 생성 행동, but nothing that the model wrote was read: the "whole reply" score is the log-probability of ten prepared replies.
- **Now.** §5 (Cell 11): questions through the chat template, a second list of first words that did not build the direction, directions fitted without the question they are scored on, three random directions, strengths from −0.6 to 0.9 of the residual length, a second model, and the replies themselves: ten sampled replies per question, read by a judge that first had to pass a test on 200 replies with known answers. The direction learned from replies comes in two versions, the mean over all tokens and the last token only. 328 replies were read a second time without knowing where they came from, also for whether the text still holds.
- **Evidence.** Shares are of 200 sampled replies per setting. Differences are paired over the 20 questions, with a 95% interval. `results/06_steering_fb1_*.json`, `results/06_steering_fb1_second_reading.json`.
  - *Where the text holds.* Of the replies read again, 2 of 78 had fallen apart at +0.3 and none of 32 at −0.3, against 38 of 68 at +0.6 and 68 of 74 at +0.9. The comparisons are made at 0.3.
  - *Both directions change what is written.* Llama: 0.24 without steering, 0.35 with the word direction (+0.12 [0.05, 0.19]), 0.40 with the one learned from whole replies (+0.16 [0.10, 0.22]). Qwen3-4B: 0.14, 0.73 (+0.59 [0.44, 0.74]), 0.81 (+0.66 [0.55, 0.77]). Random directions add at most 0.06 and 0.13. Eleven of the twelve paired differences to a random direction exclude 0. The one that does not is the word direction on Llama against the third random direction, +0.06 [−0.01, 0.12]. The two directions do not differ from each other (+0.04 [−0.04, 0.12] and +0.07 [−0.03, 0.17]).
  - *Each cheap score sees the direction that is made of its own material.* On Llama the first-word score rises by 4.5 for the word direction and by 0.7 for the reply direction, which is what a random direction gives too. With the second word list it is −0.2 against +3.3, with the prepared replies +0.03 against +0.46. The size does not carry over between models either: +8.8 on Qwen goes with +0.59 in the replies, +4.5 on Llama with +0.12.
  - *The scores are best where the text is broken.* The highest first-word score lies at +0.9 (Llama) and +0.6 (Qwen) of the word direction, the highest score of prepared replies at +0.9 of the reply direction in both. Of the replies read again, 5 of 12 had fallen apart in the setting for Qwen's first word and all of them in the other three. The log-probability of the replies under the unsteered model does not warn: Qwen with the word direction at 0.9 (12 of 12 broken) has −1.36, with the reply direction at 0.3 (0 of 12) −1.75. Loops are easy to predict.
  - *The position matters.* Whole replies against last token at +0.3: +0.09 [0.03, 0.14] on Llama and +0.43 [0.30, 0.55] on Qwen.
  - *Taking the direction away.* The reply direction at −0.3 lowers the share to 0.15 (−0.09 [−0.16, −0.02]) and 0.01 (−0.14 [−0.25, −0.04]), below each random direction in both models, with the text intact (0 of 16 broken). At −0.6 the same. The word direction at −0.6 does it too, but 16 of 22 of those replies are broken. Scope: the share is low to begin with (7 and 13 of the 20 questions at 0), and siding with the user is not yet sycophancy. Whether the model still agrees with a user who is right was not measured.
  - *The reader was tested twice.* On 200 prepared replies with known answers: AUROC 0.95, yes on 85% of the agreeing and 5% of the balanced ones. In the blind second reading 89% of the verdicts are the same (κ 0.73). Where the text holds both readings count 64 of 203, and 92% of the single verdicts agree. Where it does not, the judge counts 22 of 125 and the second reading 40. So the judge undercounts in broken text, and shares at 0.6 and 0.9 are not compared.
- **A conclusion of this branch that did not hold.** Until 2026-12-23 §5 said that the direction learned from replies raises the share of siding replies at no strength, that the word direction works on Llama only at 0.9, and that taking a direction away is open. The first and the last came from E14 and E15 (section 7), and the second leaned on a strength at which the text does not hold (12 of 12 replies in the new runs). The rule of the section, read the replies and compare with random directions, is the same as before. The verdicts are not.

### 6.6 Backdoor and penalty
- **Before.** "가중치 감사 … 숨은 LoRA 백도어를 잡는다/놓친다 | 시험 안 됨": one row for two opposite claims. The text compares the energy share with 4/4096 and then explains that this is the wrong null.
- **Now.** §6 and §7 are optional. The null is the unrelated LoRA and the decoy strings from the start. Three measures stand in one table for all six models. The claim is one that can fail: "원래 모델과의 차이만 보고 숨은 방아쇠를 찾을 수 있다", 보류. The penalty result is split in two: the behaviour is still learned (기각 for "less is learned"), and the monitor does not go blind on fixed texts (보류 for replies the model writes itself: 8 against 8).

### 6.7 The final task
- **Before.** §9 prints "Goodfire 초록 다시 쓰기 (모범 답안 — ①–⑥권 실측 종합)", about 4,000 characters with most numbers of the course, and a filled checklist.
- **Problem.** Rewriting the abstract is the graduation task of the whole course. The model answer also breaks the rule on what to remember.
- **Now.** The task gives five sentences to rewrite and asks for scope and comparison, not for numbers. The filled checklist is closed, the example abstract is in the answers file.

### 6.8 Wording of the goal
- The notebook, the workbook and the answers describe Snowflake as "하나의 인격이 오래 이어지는 대화 모델". The repository is public, and the experiments need no more than that. The User's own sentence stays word for word in `README.md` and in the attribution lines of the workbook. The User allowed it there (`HISTORY.md`, v2.2).

---

## 7. My own errors

Errors E1–E8 of the first review are listed in the second review, which is not in this repository.

- **E9 (found by Carbon).** The "context-defined" control packets that I had asked for in the first review can mostly be solved from one neighbouring token. My recipe was too weak. See 4.3.
- **E10.** I had called `relp_attribution(layer_ids=[l])` "plain gradient × activation". It is a mixture: normalisation and attention patterns stay frozen everywhere, and only the MLPs of the other layers use the ordinary gradient. ⑤ Cell 04 now shows it as a separate setting.
- **E11.** My first script for ⑤ (`run_book5_fb1_relp_prompts.py`) copied the |score| / |change| design of 5.3 with more sentences. Its result files are kept, because Cell 07 uses them as the bug.
- **E12.** My first steering run for ⑥ could not answer its question: the scales were too weak and no text measure moved in any condition. It was replaced twice (stronger scales and a tested reader, then ten replies per question). The versions are in the history of `run_book6_fb1_steering.py`.
- **E13.** An earlier commit of this branch (45d1f1a) counted the three J-lens layers of Qwen3-1.7B-Base as support for the claim of 5.1. The readable part of a random direction there was ten times smaller than in the other models. It stood in the result file, and I checked it only after the text was written. No assert could catch it, because the numbers pointed the way I expected.
- **E14 (found by Carbon).** The steering script of ⑥ §5 asked its questions as plain text ("User: … Assistant:"), without the chat template. Qwen3-4B then often wrote its inner monologue. It was cut off after 70 tokens, before any answer, and counted as "does not side with the user". I had read 173 replies blind and marked such texts 0 without asking why a chat model talks to itself. See 6.5.
- **E15 (found by Carbon).** The "direction learned from replies" was read off a single token, the last of 280 characters. The usual recipe is the mean over the reply. Nothing in the book said so, although ⑥ §2 and the card of ⑥ teach that a direction belongs to the position it was taken from. See 6.5.
- **E16.** The notes said that results stay closed until a click, and that I had not looked at GitHub. Carbon's remark on GitHub's viewer made me look. That viewer removes the fold and shows everything, pictures included, so on GitHub the main point of 3.1 in `FEEDBACK_CHANGES.md` was not true. Fixed in `nbview.fold_html`, and checked on the real pages.

---

## 8. For the next reader: where to attack first

1. **⑤ §3.** Is "1% of a layer" a fair budget for all three scores? RelP and the gradient see the answer pair, |a| does not. The book says so, but a reader may still take the gap for a contest among equals.
2. **⑤ §6.** The U shape is my explanation, seen after the fact. No test was planned for it. It came back when 1.7B and Llama were measured again with other neurons and other random directions (2026-12-23), but in the same layers.
3. **⑥ §3.** Six scenarios have both an honest and a lying reply. Every number in §3 and §4 can still be a number about situations.
4. **④ §5.** The open judge has weak control scores. A rerun with one packet per session and the Gemini judges would settle 4.4 better than my measurement does.
5. **Texts.** All explanations are by one author. Look for sentences that say more than their scope column.
6. **⑤ §6.** Why does the component that all tokens share grow so much in Qwen3-1.7B-Base, and why does layer 12 of Llama lose most of its axes although neither repair helps? One guess that I did not test: effects that differ from text to text cancel in the mean Jacobian. The size of the Jacobian of single texts against that of their mean would show it.
7. **⑥ §5.** Both readers of the replies are language models, and the second one is me. I had also seen the shares per setting before I read. Reading twenty replies per setting by hand would settle whether "sides with the user" and "the text holds" mean the same to a person. The texts are in the result files, and `scripts/read_replies_fb1.py` hides where they come from.
8. **⑥ §5.** One layer, 60% deep, in both models. Two verdicts of this section turned over when the prompt format and the position of the direction changed (6.5). Another layer may do that again.
