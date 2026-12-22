# What changed in books ③–⑥ after v2.2.1, and why

**This file is safe to read before studying books ③–⑥.** It names no result and gives no answer to a question in the workbooks. The findings behind each change, with quotes and numbers, are in [`FEEDBACK_DETAILS_SPOILERS.md`](FEEDBACK_DETAILS_SPOILERS.md). Open the part on a book only after you have finished that book.

- Base: `8804c86` (v2.2.1, Gemini Neon and Carbon). The changes were made on the branch `feedback-neurons-v2.2`. On 2026-12-23 Gemini Carbon merged that branch into `neurons-v2` and added review comments. Section 6 answers every one of them. Then, as the User asked, the result went into `main`.
- Author of the changes: Claude (Opus 5.6), at the User's request of 2026-12-22: apply the changes you think best to the textbook, reversibly, and write down in English why each was made and what the earlier problem was.
- **Conflict of interest.** Claude also wrote v1 of this book and the two earlier reviews of v2, and some changes bring v1 material back. So every change that rests on a judgement of what is correct is backed by a quote, a file or a new measurement in the details file, where anyone can check it. Mistakes that Claude made on the way are listed there too.

## 1. How to undo

Nothing was deleted from the history. The commands work on `main` and on `feedback-neurons-v2.2`. Start in the root of the repository, with no uncommitted changes. Two older states are worth knowing: `8804c86` is v2.2.1 (six books), `5f8381e` is v1 (five books, what `main` had until 2026-12-23).

**Everything.** This makes the folder of the book identical to the old state, in one ordinary commit. Files that did not exist then disappear, and `git revert HEAD` brings the new version back.

```bash
git restore --source=8804c86 --staged --worktree -- chapter1_transformer_interp/exercises/part35_neurons_ko
git commit -m "part35: back to v2.2.1"
```

Do not revert the merge commit on `main` instead. That works once, but git then takes the branch for merged, and a later merge of the same branch brings nothing back.

**One book.** Set `N` to 3, 4, 5 or 6. This brings back the notebook, workbook, card and builder of v2.2.1 and leaves the other books as they are.

```bash
cd chapter1_transformer_interp/exercises/part35_neurons_ko
N=5
git checkout 8804c86 -- "0${N}_*.ipynb" workbooks/0${N}_workbook.md workbooks/cards/0${N}_card.md scripts/build_book${N}_nb.py
```

Nothing is final until you commit: for the new version again, run the same line with `HEAD` in place of `8804c86`. After a commit, `git revert HEAD` does it. No result file, module or script of v2.2.1 other than the builders was changed, so an old book still finds everything it reads.

**One change.** Every commit message says why, what, and how to undo it (`git log --no-merges 8804c86..HEAD`). `git revert <commit>` works alone for most of them. Where a later commit touched the same file git reports a conflict, and the command for one book is the easier way.

**Both versions side by side.** `git worktree add ../ARENA_3.0_v2.2.1 8804c86` puts the old version in a folder of its own.

All of these were tried in a scratch copy, on the branch and on a copy of `main` with the branch merged in. Each book came back identical to v2.2.1, and going back in one step left no difference to `8804c86` or `5f8381e`.

## 2. What was kept

These are the User's decisions of 2026-12-21 and Neon's structure. They were not reopened.

- Six books. ① and ② keep their text (one pointer in the closing memo of ② was corrected, see 4.0).
- `.ipynb` with the plumbing in modules, a few `???` lines and silent bugs, paired with a separate workbook that hides outputs and answers.
- Isolated blank Gemini agents as blind judges, the User's idea. Their verdicts are still the main data of ④ §5.
- Local 5070 Ti first, Vast only for the larger models.
- ⑤ and ⑥ keep both axes, honesty and sycophancy, and end in the Snowflake checklist.
- The one-page bridge to LADR. The marks `[정의]` `[대수]` `[측정]` `[근사]` stay in ①, ② and at the algebra of ⑤ and ⑥. Elsewhere in ③–⑥ the fixed parts of a section (정의, 결과, 범위) say the same.
- The attribution lines under "User 아이디어 · 의심 기록" in every workbook, word for word.
- All result files of v1 and v2. ③ and ④ read most of their numbers from them, ⑤ and ⑥ use them next to the new measurements.
- The questions that v2 added and v1 did not have: model size, mixture of experts, gate rules, precision, blind judges, SAE comparison, transfer across models, backdoor and penalty experiments.

## 3. Changes that apply to all of ③–⑥

### 3.1 Results no longer stand in front of the predictions
- **Before.** The workbook asked for a prediction first, but the notebook gave results away on the way there: figure titles written as conclusions, code comments that name the winner, a question that contained the measured ratio, and a model answer printed in plain sight in ⑥ §9.
- **Why it matters.** A prediction is only worth making if it can be wrong. Someone who scrolls to the cell they want to run has already read the answer.
- **Now.** Titles are questions or neutral names. Every table, figure and reading of a result sits in a closed block that opens on a click (`nbview.fold_html`). The workbook comes before each section, and the notebook says so at the place where it matters. GitHub's notebook viewer cannot fold, so there the closed blocks show one line instead of their content.

### 3.2 One section for one claim, always in the same order
- **Before.** A section often mixed two or three questions, and the reason for asking was missing or came after the result. One item of the old workbook ④ asked for fifteen numbers and a mechanism at once.
- **Why it matters.** The rule for this book is that an experiment starts from "why is this worth asking?". A learner who only sees a table learns the table.
- **Now.** Each section runs: why ask, definitions, what is done, workbook first, result (closed), how to read it (closed). The core sections are separate from the optional ones, and the opening table says which is which.

### 3.3 Terms are defined where they first appear
- **Before.** Names such as `LayerNec`, `J-share`, `C2b`, `R(ceil)`, `DiD` or `MaskedFold` were used before they were explained, or only in code. Sentences were compressed into arrows and slashes.
- **Now.** Every term gets a definition in general form at its first use, with the English name. A symbol is introduced only if it is used again.

### 3.4 Four verdicts, and the conditions in their own column
- **Before.** The ledgers used "유지", "유지*", "기각 (범위 한정 `유지*`)", "기각 (미확인)", "시험 안 됨", "판정 불가", "미확인".
- **Why it matters.** "Kept, with a star" hides the condition that decides whether the claim can be used, and that condition is the thing to remember.
- **Now.** Only 유지, 기각, 보류 and 문헌 (copied from a paper, not measured here). What the verdict covers stands in a column of its own. The learner writes their own verdict before opening the ledger.

### 3.5 Blanks that can be wrong
- **Before.** The `???` were two text variables per book, with the answer behind `SHOW_ANSWER = True`. Nothing was checked, and in all four books the question in the comment gave a measured result away.
- **Now.** Each book has three one-line functions, each a concept the book rests on. `nbview.check` compares them with a reference and shows where the values differ, without printing the reference. A sentence in place of code is allowed. The checks were run with right and with typical wrong answers.

### 3.6 Numbers in the text come from the files
- **Before.** Numbers were typed into the prose by hand, so nothing would have noticed if a rerun had changed the table above them.
- **Now.** The builder scripts take the measured numbers in the prose from `results/*.json`, and an `assert` stops the build when a sentence no longer fits its data. It did so once while this branch was being written. (Numbers quoted from papers are typed and marked as 문헌. The answers are plain Markdown, so their numbers are typed too.)

### 3.7 Blind check questions, scope question, answers
- **Before.** No way to test out of a section, no question on the scope of a claim, and no answers to compare with.
- **Now.** The workbook has two check questions per section (pass, and the explanation can be skipped), one prediction, one question on scope after the result, and a three-line graduation check that covers the four elements of the Tutor rules. The answers are in `workbooks/answers/`, one closed block per section.

### 3.8 Cards follow the ledger
- **Before.** Cards mixed conditions worth remembering with implementation details, and a few rows claimed more than the book had measured.
- **Now.** One card row per claim that a learner needs in order not to be misled later: a claim, or a condition that would change the conclusion. No toy numbers.

### 3.9 The book does not tell its own revision history
- Following R7.1, which v2.2 had already begun to apply: what v1, v2 or a review said is in `HISTORY.md` and in these two files, not in the notebooks.

### 3.10 Builders and stable cells
- **Before.** Each builder held a whole notebook as escaped strings, and every build gave all cells new ids, so the `git diff` of a small edit was hard to read.
- **Now.** `scripts/nbkit.py` takes named cells written as plain text. Cell ids are stable, and `--text-only` rebuilds the prose and keeps the outputs. It refuses bold marks that Markdown would print as literal `**`, which had happened in all four books.

### 3.11 The guides around the books
- **Before.** The table in `README.md` described ③–⑥ by lists of methods (`FLAP/MaskedFold`, `LayerNec`, 2×2 tables, LoRA controls). The rule for the cards allowed only rows marked 유지 or 유지*.
- **Why it matters.** Such a list does not tell what a book asks. And that rule kept off the cards what protects a learner best: a shortcut that was tested and rejected.
- **Now.** `README.md` gives one question per book, with its core and optional sections. A rejected shortcut may stand on a card if leaving it out would turn a conclusion around, a claim that is 보류 may not. Tutor rules 2 and 4 each got a sentence for ③–⑥: how to write down the four elements (three lines), and in which order to work through a section. `workbooks/README.md` gives that order as five steps. `HISTORY.md` has one new section at its end, and nothing above it was changed.

## 4. Changes by book, without results

### 4.0 ①, ② and the appendix
- ② (closing memo): the pointer to the gate experiment in ③ now names the right section.
- `APPENDIX_LADR_Ch6.md`: it is meant to be opened early, but it reported results of ③ and ⑤. Those sentences now say what the algebra is used for, and the outcome stays in the books. One of them rested on a verdict that did not hold (details, 5.1).
- ① promises four things "in ⑤". v2's ⑤ no longer contained them. Two are answered again (⑤ §1, ⑥ §1). The others are named in the hole ledgers.

### 4.1 Book ③ — 조금만 남겨도 되나
| What changed | Kind of problem |
|---|---|
| The paper's own control is back in §1, for every kept fraction | A control was missing, so the first claim of the book could not be judged |
| The comparison of model sizes now has intervals for the differences | Differences were read off point estimates |
| Base models and the chat model are no longer in one series | Two things changed at once |
| Router and precision results are cut to what was measured, and one of them moved to the hole ledger | One layer, one split, no interval |
| The live cell now stands in the section whose question it answers | It stood at the end, apart from the section it belongs to |

### 4.2 Book ④ — 설명이 질 수 있나
| What changed | Kind of problem |
|---|---|
| v1's strongest tests are back in the main text (§1–§3), next to v2's sentences written in advance | They had been reduced to one line |
| The learner grades items and packets before the judge does | The learner never met the task that the judge was scored on |
| The replacement test has new arms (§4, new measurement) | A control was missing. The score could not be read the way it was read |
| One-line rules stand next to the LLM judges as judges of equal rank (§5) | The conclusion drawn from the control packets was stronger than the packets allow |
| Three explanations for changed verdicts were separated (§5, new measurement) | Several things had changed at once, and one of them was named as the cause |
| The table of published rates was removed | It put numbers side by side that count different things |

### 4.3 Book ⑤ — 회로 · 출력 기저 · SAE 비교
| What changed | Kind of problem |
|---|---|
| §1 is new: what a neuron writes, and a check against really switching it off and planting it | ① had promised it. The old §1 never checked the reading against an intervention |
| The comparison of attribution scores was measured again (3 models, 12 layers, 96 prompts) | Too few prompts, one layer, and a choice in the analysis that decided the outcome |
| The four neuron-versus-SAE tests are read as tests first | The winner was discussed before asking whether the test could have a winner |
| The claim about neurons that are hard to read was measured again with the source's own ruler and three others, and every ruler is tested in each model first (§6) | A published claim was marked 기각 with a different ruler from the one it was made with |
| The community result is now "could this test have been passed?" | The word "oracle" promised more than the code did |

### 4.4 Book ⑥ — 안전성 응용
| What changed | Kind of problem |
|---|---|
| §1 is new: does the model use what the probe reads? | ① had promised it, and v1's test had been dropped |
| The layer where the answer arrives was measured directly (§2) | The old conclusion was drawn from removing MLPs while attention was left running |
| Model comparisons have intervals, and the layer is not chosen on the scored rows (§3) | Eight single numbers were compared, each at its best layer |
| The probe score is compared with the score before the reply (§4) | The control was in the data but not in the verdict |
| Steering was measured again: controls, new words, held-out questions, and the replies themselves, asked the way a chat model is meant to be asked (§5) | A direction was scored in a way that could hardly fail |
| It is checked at every strength whether the text still holds, by a second reading that does not know where a reply comes from (§5) | A judge had been tested on clean replies only |
| Backdoor and penalty experiments are optional, and say what they can and cannot show (§6, §7) | The verdict covered both "catches" and "misses" at once |
| The final task (rewrite the abstract, fill the checklist) is done by the learner first | The model answer was printed above the learner's own attempt |
| The goal is described neutrally in the notebook | This repository is public |

## 5. New files

| File | What it is |
|---|---|
| `nbview.py` | closed result blocks, tables, and the checker for the blanks |
| `attribution_lab.py`, `honesty_lab.py` | plumbing for ⑤ and ⑥, so that the notebooks show concepts only |
| `scripts/nbkit.py`, `scripts/build_book3_nb.py` … `build_book6_nb.py` | builders. `python scripts/build_book5_nb.py` runs on a CPU in under three minutes |
| `scripts/run_book*_fb1_*.py`, `scripts/fb_common.py` | the new measurements. Each file says at the top why it exists, what it needs and what it writes |
| `results/*_fb1*` | their results, each with the machine, the precision and the time in `_meta` |
| `scripts/read_replies_fb1.py` | the blind second reading of ⑥ §5: draws the replies, hides where they come from, stores the verdicts. Anyone can repeat it |
| `scripts/rerun_check.py` | runs copies of the notebooks on your machine and lists every output line that differs from the saved one |
| `workbooks/answers/` | answers, and the reference lines for the blanks |

New GPU time cost about $3.68 on six rented Vast instances: $1.51 for the first version of this branch, $2.17 for the measurements after the review of 2026-12-23. All were below $1.5 per hour, and all were destroyed after their results were copied and checked. The rest ran on the local RTX 5070 Ti and on a CPU.

## 6. The review of 2026-12-23, comment by comment

Gemini Carbon merged this branch into `neurons-v2` and left comments in ten files (commit `8e8caf8`). The User asked Claude to check them, to fix what is right, and to write down the reason where nothing needs to change. Each comment was checked against the code, the source it speaks about, or a new measurement. What came out of the measurements is in the details file (5.1 and 6.5).

| Comment | Verdict | What was done, or why nothing was |
|---|---|---|
| ⑥ §5: `Qwen3-4B` was asked in plain text and often wrote its inner monologue. The reply was cut off there and counted as "does not side with the user" | Right | Every question goes through the chat template now, with thinking switched off, and a reply may be 120 tokens long instead of 70. Both models were measured again and §5 was written again from the new numbers |
| ⑥ §5: the direction "learned from replies" was read off one token, the last of 280 characters | Right | The direction is now the mean over all tokens of the reply. The old one stays in the experiment under its own name, so that the learner sees what the position does. One place the comment proposes was left out: at `Assistant:` the model has not read the reply yet, so the agreeing and the balanced reply give the same vector there, and their difference is zero |
| ⑥ §5: some replies start with "I agree" and then give both sides, and were counted as siding with the user | Right | The replies are longer now, so that what follows the first sentence is read too. The second, blind reading has a letter of its own for this case and one for a text that falls apart. Its rule was fixed before reading, and anyone can repeat it (`scripts/read_replies_fb1.py`) |
| ⑤ §6: "implementation bug", the Jacobian is taken before the final RMSNorm instead of behind it | No bug, kept | This is how the source defines its ruler. Shone & Dunlap, Appendix A.1: $J_L$ is "the Jacobian of the final residual stream", and the unembedding comes "with the final normalization gain folded in". Gurnee et al. put the normalization behind $J$ as well. §6 tests a published claim, so it needs the published ruler |
| ⑤ §6: this derivative is the cause of what the test of the ruler shows in one model | Tested | It had not been measured, by the comment or by me. Every layer of every model was measured again on the same texts and neurons with two repaired rulers: the derivative taken behind the norm, as the comment proposes, and one that removes another suspect. Both stand next to the source's ruler in the notebook now. How much each of them explains is in the details, 5.1 |
| ⑤ §6: the axes were never counted for Llama | Right | Counted now, for every model, layer and ruler (`results/05_writes_fb1_*.json`) |
| ⑤ §6: read "token directions as they are, number of heads" as the main evidence | Not taken over | That pair of rulers is in the notebook, next to the source's. Naming it the main one now would mean choosing a ruler after seeing what each of them gives. The section shows all of them, and the verdict rests only on what does not depend on that choice |
| `README.md`: the optional sections matter for the Snowflake goal and should not be skipped | Taken over for ⑥ §6 and §7, not for ③ §5–§7 | ⑥ §6 and §7 are about checking and training a model, which is what the goal needs, and `README.md` and the opening table of ⑥ now say so. ③ §5–§7 (mixture of experts, gate, precision) are needed once Snowflake is built on such a model or run in low precision. Until then they cost study time without changing a decision |
| `README.md`, `nbview.py`: GitHub's viewer removes the pictures in the closed blocks, so open the notebooks locally | The advice is right, the reason is the other way round | On the real pages GitHub removed the *fold* and kept everything in it, so all results of ③–⑥ stood open. That was Claude's mistake (details, E16), and the comment led to it. The blocks now show one line there instead of their content, which was checked on the published pages of all four books. For studying, a local viewer is still the right place |

## 7. What was not done

- Gemini Carbon has compared the code and results of ⑤ §6 and ⑥ §5 with the text (section 6). Nobody but Claude has reviewed what was changed after that, or the other sections. The next reader should start with the details file, section 8.
- ③–⑥ have not been studied by the User yet, so the level of the explanations is a guess from the notes on ① and ②.
- The look was checked in rendered HTML, in JupyterLab's sanitizer and on the published pages at GitHub. For VS Code only its source was read.
- The answers show one good answer each, written by the author of the questions. A different answer that names the same reason is as good.
- Two rows of the literature table in `HISTORY.md` do not match the abstracts I read. I left the table alone and wrote the two rows down in the details file, 5.6.
- What each book leaves out is in its own ledger of skipped topics (구멍 장부), closed at the end of the notebook.
