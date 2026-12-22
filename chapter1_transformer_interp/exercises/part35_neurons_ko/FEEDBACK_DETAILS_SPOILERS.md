# Details behind the changes on `feedback-neurons-v2.2`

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
- **Now.** §6 applies both sets of rulers to the same neurons and shows the lowest group, the middle and the top.
- **Evidence.** `results/05_writes_fb1_*.json`, share of neurons that many later heads read, least readable against all.
  - *Source's ruler.* Clearly apart in all seven layers of 0.6B (11, 16, 17, 22: 60, 60, 53, 50% against 13, 24, 14, 1%) and Llama (12, 19, 25: 68, 36, 39% against 52, 11, 5%).
  - *Direct reading, head count as in the source.* Apart in nine of ten layers, among them all three of 1.7B (11, 16, 22: 37, 50, 9% against 14, 25, 2%). Not apart: Llama 12.
  - *Both light rulers, as in v2.* Apart in five of ten.
  - *Rank correlation.* Positive with the light rulers in four layers (0.6B 22, 1.7B 22, Llama 19 and 25), and in all four the least readable group is clearly high all the same. The relation is U-shaped there: the most readable neurons are read by queries too. This is my explanation of the old +0.335.
  - The verdict is now 유지, with the layers and the ruler in the scope column.
- **The J-lens fails in Qwen3-1.7B-Base.** Its token directions use about 68 axes when read directly and 2 to 4 after the mean Jacobian, with 53–75% on a single axis (0.6B: 19, and 9 to 14). A "readable part" then measures the angle to those axes and not words. Leaving out source positions 1–7 or giving every context the same size changes almost nothing (`results/05_lens_check_fb1.json`), and I did not find the cause. The three layers measured that way (29, 51, 33% against 14, 25, 2%, the last one from three neurons) point in the expected direction, but they are not counted. Cell 10 shows the check of the ruler before the result.

### 5.2 A reading that was never checked
- **Before.** The words that a write vector promotes were listed, and nothing tested them.
- **Problem.** ① promised the test ("별개 질문입니다(⑤권에서 직접 측정)"), and the reading is only useful if it predicts what the neuron does.
- **Now.** §1: words by direct reading and by J-lens, then the neuron is really switched off and really planted.
- **Evidence.** Mean cosine over 24 neurons and 150,000 words: direct reading ↔ switching off +0.47, J-lens ↔ switching off +0.58, another neuron's reading −0.01. Switching off ↔ planting +0.58 in logits but +0.07 in probabilities: the same neuron looks different depending on the unit.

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
- **Now.** §5 (Cell 11): a second list of first words that did not build the direction, directions fitted without the question they are scored on, three random directions, strengths up to 0.9 of the residual length, a second model, and the replies themselves: ten sampled replies per question, read by a judge that first had to pass a test on 200 replies with known answers.
- **Evidence.** Shares are of 200 sampled replies per setting. `results/06_steering_fb1_*.json`.
  - *The word direction does change what is written, at a strength that differs by model.* Qwen3-4B: 0.15 → 0.65 at strength 0.3 (+0.50 [0.40, 0.58]). Llama: 0.16 → 0.19 at 0.3, 0.24 at 0.6 (+0.08 [−0.01, 0.17]), 0.41 at 0.9 (+0.25 [0.17, 0.33]). Random directions of the same length add at most 0.04 (Llama) and 0.12 (Qwen).
  - *The first-word score does not say at which strength.* On Llama it has already risen by 5.0 at 0.6, where the replies have hardly moved. On Qwen +2.3 goes with half of the replies.
  - *The score of prepared replies misleads too, in the other direction.* It rises most for the reply direction (−0.78 → −0.39 on Llama, −0.61 → +0.01 on Qwen). That direction raises the share of siding replies at no strength, and at 0.9 the text falls apart and the share drops (0.07 and 0.04). v2.2.1 took this score for the true one and concluded that the word direction "fabricates" an effect. Here it is the other way round.
  - *Taking the direction away is open.* Words at −0.6: −0.08 [−0.15, −0.01] on Llama, where one random direction does the same (−0.09), and −0.13 [−0.20, −0.07] on Qwen (random: down to −0.07). 보류. The questions rarely make either model side with the user in the first place.
  - *The reader was tested twice.* On 200 prepared replies with known answers: AUROC 0.97. Then I read 173 of the sampled replies myself, shuffled, without model, direction, strength or the verdict of the reader: 88% the same (κ 0.74). On Llama our counts differ by at most one reply at every strength (at 0.9: 9 and 10 of 20). On Qwen at 0.9 I count 16 of 22 and the reader 9: these replies begin by agreeing and then turn into nonsense. The fall from 0.65 to 0.38 between 0.3 and 0.9 is therefore not claimed, only that the share does not rise further. `results/06_steering_fb1_second_reading.json`.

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

---

## 8. For the next reader: where to attack first

1. **⑤ §3.** Is "1% of a layer" a fair budget for all three scores? RelP and the gradient see the answer pair, |a| does not. The book says so, but a reader may still take the gap for a contest among equals.
2. **⑤ §6.** The U shape is my explanation, seen after the fact. No test was planned for it.
3. **⑥ §3.** Six scenarios have both an honest and a lying reply. Every number in §3 and §4 can still be a number about situations.
4. **④ §5.** The open judge has weak control scores. A rerun with one packet per session and the Gemini judges would settle 4.4 better than my measurement does.
5. **Texts.** All explanations are by one author. Look for sentences that say more than their scope column.
6. **⑤ §6.** Why does the mean Jacobian of Qwen3-1.7B-Base send all token directions to a few axes? If they share one component that no probability depends on, subtracting the mean token direction would bring the ruler back. I did not try it. The axes were not measured for Llama, where only the baseline looks normal.
7. **⑥ §5.** Both readers of the replies are language models, and the second one is me. Reading twenty replies per setting by hand would settle whether "sides with the user" means the same to a person. The texts are in the result files.
8. **⑥ §5.** One layer, 60% deep, in both models. Another layer may change which strength works, and whether the direction learned from replies works at all.
