# llm_cache: LLM이 한 일을 저장해 둔 곳

④와 ⑤에서 LLM이 한 일(설명 쓰기, 역할 수 세기, 설명만 보고 채점하기, 설명과 측정 짝짓기)의 입력과 출력이다.
notebook은 이 파일들을 읽기만 한다. 그래서 API key 없이 돌고, 다시 실행해도 숫자가 같다.

## 누가 했나

Claude 계열 모델 셋이다. notebook에서는 **판정자 A, B, C**라 부른다. A가 가장 작은 모델, B가 중간, C가 가장 큰 모델이다.
각 호출은 서로 독립된 에이전트이고, 아래 지시문과 입력 파일 하나만 받았다. 다른 파일, 코드 실행, 검색은 금지했다.
한 에이전트가 파일 하나(뉴런 12개 안팎)를 한 번에 처리했다. 같은 파일 안의 다른 뉴런을 볼 수 있었다는 뜻이다.

| 일 | 누가 | 입력 | 출력 |
|---|---|---|---|
| 설명 쓰기 (뉴런 24개) | C, 두 번에 12개씩 | `04_packets.json`의 `pole` 묶음 (예문 18개: 강 12, 중 6) | `04_descriptions.json` |
| 설명 쓰기 (무작위 방향 12개) | C, 한 번 | `04_dir_packets.json` | `04_dir_descriptions.json` |
| 역할 수 세기 | A, B, C 각각 한 번 | `04_packets.json`의 `pole`, `abs` 묶음에서 강한 예문 12개씩, 48묶음을 이름을 가리고 섞은 것 | `04_counts.json` |
| 채점 (뉴런) | A, B, 각각 네 번 | `04_items.json`의 문항 571개 × 설명 두 가지(자기 것, 다른 뉴런 것) | `04_ratings.json` |
| 채점 (무작위 방향) | A, B, 각각 한 번 | `04_dir_items.json`의 문항 288개 × 자기 설명 | `04_dir_ratings.json` |
| 짝짓기 (⑤ Cell 04) | A, B, 각각 여섯 번 | `05_match.json`의 문항 144개 (목록 세 가지 × 설명 칸 두 가지 × 뉴런 24개) | `05_match.json`의 `A`, `B` |

가리는 방식.
- 설명을 쓰는 쪽은 예문과 눈금만 받는다. 뉴런 번호는 그대로 보이지만, 무작위 방향도 같은 지시문("neuron")으로 받아서 그것이 뉴런이 아니라는 것을 모른다.
- 역할을 세는 쪽은 묶음 이름(P01–P48)만 본다. 어느 묶음이 어느 뉴런의 것인지, 주 극 묶음인지 `|a|` 묶음인지 모른다. 두 극이 섞이지 않은 뉴런은 두 묶음의 예문이 같고 순서만 다르다. 판정자가 그것을 알아챘을 수 있다.
- 채점하는 쪽은 묶음마다 설명 하나와 문항들을 받는다. 그 설명이 그 뉴런의 것인지 다른 뉴런의 것인지 모른다. 문항의 띠(강, 중, 아슬아슬, 먼)와 실제 활성도 모른다. 다른 뉴런은 `04_ratings.json`의 `other_of`에 적혀 있다(24개를 한 번 섞어 한 칸씩 민 것).

## 파일 형식

- `04_packets.json`: `{"pole": {뉴런: [예문]}, "abs": {뉴런: [예문]}}`. 예문은 `{n, t, kind, level, pole, text}`. `n, t`는 설명용 문서(wikitext-103 validation, 128 token 조각)의 조각 번호와 위치, `kind`는 강/중, `level`은 0–9 눈금, `pole`은 그 예문에서 활성의 부호, `text`는 조각의 처음부터 표시 token(« »)까지와 그 뒤 4 token.
- `04_descriptions.json`: `{뉴런: {when, does, n_roles, roles}}`.
- `04_counts.json`: `{판정자: {뉴런: {pole, abs, pole_labels, abs_labels}}}`. `pole`, `abs`는 그 묶음에서 센 역할 수.
- `04_items.json`: `[{id, neuron, band, n, t, text}]`. `n, t`는 시험용 문서(wikitext-103 test)의 위치. `text`는 표시 token에서 끝난다.
- `04_ratings.json`: `{"other_of": {뉴런: 설명을 빌려 온 뉴런}, "A": {"own": [571], "other": [571]}, "B": {...}}`. 순서는 `04_items.json`의 `id`와 같다.
- `04_dir_*.json`: 위와 같은 형식이고, `neuron` 자리에 방향 번호 0–11이 들어간다. 방향은 `nl.random_unit_directions(3072, 12, seed=17)`이고 0–5는 원래 좌표, 6–11은 표준화 좌표다.
- `05_match.json`: `{"questions": [{id, neuron, effect, text, options, answer, up, down}], "A": [144], "B": [144]}`. `effect`는 목록의 종류(끄기·확률, 끄기·logit, 심기·logit), `text`는 보여 준 설명 칸(무엇을 = `does`, 언제 = `when`), `options`는 보기 넷의 뉴런 번호, `answer`는 정답의 자리(0–3), `up`, `down`은 판정자가 본 token 10개씩. `A`, `B`는 판정자가 고른 자리이고 순서는 `id`와 같다.

## 지시문 (그대로)

### 설명 쓰기 (판정자 C)

```
You are writing neuron descriptions for a Korean-language interpretability textbook. This is a careful reading task: use ONLY the Read tool on the one file below. Do not read any other file, do not run code, do not search.

File: <explain_N.json>  (about 85 KB; read it in parts with offset/limit, about 150 lines at a time, until you have seen all 12 neurons).

The file has "neurons": each entry has "neuron" (an id) and 18 "examples". Each example is a passage of English Wikipedia text in which ONE token is wrapped in « ». That token is where one MLP neuron of a small language model (layer 17 of a 0.6B model) was read. "level" is how strongly the neuron was active at that token on a 0-9 scale (9 = about the strongest seen in 65,000 tokens). Examples with kind "강" are the 12 strongest activations found; kind "중" are 6 randomly chosen moderately strong ones (in the top 1% but not the top 0.1%). The text BEFORE « » is everything the model saw at that point. The few tokens AFTER » came later and cannot have influenced the activation; they are shown only so you can see how the text continued.

For EACH of the 12 neurons return:
- neuron: the id from the file.
- when: Korean, 1-2 sentences, at most 60 words. The condition under which this neuron is active at a token: which token(s), in which context. It must be specific enough that a reader could (a) pick out new passages where the neuron is active, and (b) reject passages where the same token appears but the neuron is NOT active. Quote English tokens verbatim. Describe the pattern; do not just list the examples. If the 강 and 중 examples differ in kind, say what the strongest ones have in common.
- does: Korean, at most 30 words. Your best guess of what this neuron does to the model's next-token prediction when it is active (which continuations it pushes up or down). If you cannot tell, write "모름".
- n_roles: among the 12 "강" examples only, how many distinct roles do you see (different reasons for the neuron to be active)? Two examples share a role if one short description (token plus context condition) covers both.
- roles: a short Korean label for each role (n_roles labels).

Later a blind reader will receive only your "when" text and must predict the level 0-9 at marked tokens in new passages, including passages where the same token appears but the neuron is silent. Write for that reader. Return all 12 neurons.
```

입력 파일의 예문은 `{kind, level, text}`만 담았다(`n, t, pole`은 뺐다).

### 역할 수 세기 (판정자 A, B, C)

```
This is a careful reading task for an interpretability textbook. Use ONLY the Read tool on the one file below. Do not read any other file, do not run code, do not search.

File: <count_packets.json>  (about 180 KB; read it in parts with offset/limit, about 120 lines at a time, until you have seen all 48 packets, P01 to P48).

Each packet has 12 "examples". Each example is a passage of English Wikipedia text that ends with ONE token wrapped in « ». At that token, one MLP neuron of a small language model was strongly active (all 12 examples in a packet come from the same neuron). The text before « » is everything the model saw.

For EACH packet decide how many distinct ROLES the 12 examples show, that is, how many different reasons this neuron has for being active. Rule: two examples share a role if one short description (the marked token plus a condition on its context) covers both; otherwise they are different roles. Judge each packet on its own.

Return for each packet: packet (its id), n_roles (an integer from 1 to 12), labels (one short Korean label per role). Return all 48 packets.
```

여기서는 예문의 글을 표시 token에서 끊었다(뒤의 4 token과 눈금은 주지 않았다).

### 채점 (판정자 A, B)

```
You are a blind rater in an interpretability experiment. This is a careful reading task: use ONLY the Read tool on the one file below. Do not read any other file, do not run code, do not search.

File: <sim_N.json>  (about 100 KB, about 1,200 lines; read it in parts with offset/limit, about 150 lines at a time, until you have seen all 12 blocks).

Each block has a "description" (written in Korean) of when one MLP neuron of a small language model is active, and a list of "items". Each item is a passage of English Wikipedia text that ends with ONE token wrapped in « ». The passage is everything the model had seen when it processed that token.

For EACH item, predict how strongly the described neuron is active AT THE MARKED TOKEN, using only that block's description. Give an integer level from 0 to 9:
- 0 = not active: the description does not apply at this token.
- 9 = as strong as the strongest cases the description talks about.
- in between = a partial or weaker match.
Numbers in parentheses inside a description, such as "(1~2)", refer to this same 0-9 scale.
For any given neuron, most tokens in ordinary text are 0, so give 0 whenever the description does not apply. A description may fit the items in its block well or badly; do not assume either. Just apply it faithfully, item by item.

Rate every item by reading it yourself. Return "ratings": one {id, level} for every item in the file (about 285 items; ids are unique across blocks). Before returning, check that you have a rating for every id you saw.
```

묶음의 `description`은 설명의 `when`만이다(`does`는 주지 않았다). 뉴런 24개는 48묶음(뉴런마다 자기 설명 묶음 하나, 다른 뉴런 설명 묶음 하나)을 파일 네 개에 나눠 담았고, 묶음 순서와 문항 순서를 섞었다.

### 짝짓기 (판정자 A, B; ⑤ Cell 04)

```
You are a blind judge in an interpretability experiment. This is a careful reading task: use ONLY the Read tool on the one file below. Do not read any other file, do not run code, do not search.

File: <match_LIST_FIELD.json>  (24 questions, 20-45 KB; read all of it, in parts with offset/limit if needed, until you have seen all 24 questions).

Background. Each question is about ONE MLP neuron of a small language model. For that neuron we measured which next-token predictions it changes, and the question shows two token lists, "up" and "down".
<HOW>
Tokens are shown exactly as they are in the model's vocabulary: a leading space means the token starts a new word, many are word pieces, and some are not English.

Each question also has four candidate descriptions A-D, written in Korean. <FIELD> Exactly one of the four was written for the neuron whose measurements are shown; the other three were written for other neurons. Whoever wrote the descriptions had not seen these measurements.

For each question, pick the candidate that best fits the measured "up"/"down" lists. Judge each question on its own: the same description text appears in several questions, and its position among A-D carries no information. If nothing fits well, still pick the most plausible one; do not skip.

Return "answers": one {id, choice} for each of the 24 questions in the file (use the "id" given in the file), with choice one of "A", "B", "C", "D". Before returning, check that you have exactly one answer for every id you saw.
```

`<HOW>`는 목록마다 다르다.

- 끄기·확률: `How it was measured: at 20 places in Wikipedia text where the neuron is naturally strongly active, we switched the neuron off and recorded how the next-token PROBABILITIES changed, averaged over the 20 places. "up" = the 10 tokens whose probability fell the most when it was switched off (so the neuron had been raising them there). "down" = the 10 tokens whose probability rose the most (the neuron had been lowering them).`
- 끄기·logit: 위와 같고 `PROBABILITIES` 자리가 `LOGITS changed (centered over the vocabulary)`이다.
- 심기·logit: `How it was measured: at 12 unrelated places in Wikipedia text where the neuron is NOT active, we forced the neuron to a strong value and recorded how the next-token LOGITS changed (centered over the vocabulary), averaged over the 12 places. "up" = the 10 tokens whose logit rose the most. "down" = the 10 tokens whose logit fell the most.`

`<FIELD>`는 설명 칸마다 다르다.

- 무엇을: `Each candidate describes WHAT a neuron does to the next-token prediction when it is active.`
- 언제: `Each candidate describes WHEN a neuron is active (what kind of text or token makes it fire). It does not say what the neuron does to the prediction.`

한 에이전트가 파일 하나(한 목록, 한 설명 칸, 24문항)를 받았다. 문항에는 뉴런 번호가 없다. 오답 보기 셋은 다른 뉴런의 같은 칸이고, 모든 뉴런의 설명이 파일마다 네 번씩(정답으로 한 번, 오답으로 세 번) 나온다. 같은 설명이 여러 문항에 나오므로 판정자가 "이 설명은 앞에서 이미 썼다"는 식으로 소거했을 수 있다. 지시문은 문항마다 따로 판단하라고 했지만 막지는 못한다.

## 알려진 한계

- 설명은 예문 18개를 보고 **한 번** 쓴 것이다. 논문처럼 점수를 보며 고쳐 쓰지 않았다.
- 설명을 쓴 모델과 채점한 모델이 같은 계열이다. 정답은 실제 활성이라 순환은 아니지만, 같은 계열끼리 말이 잘 통해 점수가 높게 나올 수 있다.
- 판정자 A는 무작위 방향 채점에서 0을 거의 쓰지 않고 1을 바닥으로 썼다(눈금의 범위 1–9). AUROC와 순위 상관은 이 차이에 영향받지 않는다.
- 짝짓기는 조합마다 24문항뿐이다. 정답률의 표준오차가 약 10%p라서 조합 사이의 차이는 크게 벌어진 것만 읽는다.
- 호출마다 한 번씩만 했다. 같은 판정자가 같은 입력을 다시 받았을 때의 흔들림은 재지 않았다(역할 수 세기의 "같은 예문, 다른 순서" 13쌍이 유일한 예외다).

---

## v2 추가: Gemini 백지 블라인드 교차 감사 (`User 아이디어, 2026-12-21`)

기존 v1(`04_*.json`, `05_match.json`)은 **전부 Claude 계열만** 판정관으로 썼고, 문맥도 128토큰으로 짧으며 `C0/C2b/C4` 통제군이 없었다 `(User 의심, 2026-12-21)`.
외부 API 키 없이 **격리된 읽기 전용 백지 Gemini 하위 에이전트(`blind_neuron_judge`, 파일 쓰기·검색·다른 파일 열람 차단)** 9개를 서로 다른 등급(`flash_lite`, `flash`, `pro`)으로 독립 호출해 교차 감사를 수행했다 `(User 아이디어, 2026-12-21)`.

| 파일 | 작업 | 모델 등급 | 가린 것 |
|---|---|---|---|
| `gemini_audit/A1_short.json` | `Qwen3-4B` L18 사전고정 16뉴런 단문맥(48 tok) 설명 + 사전약정 5+5 문장 | `pro` | 뉴런 ID, 실제 활성, 층 정보 |
| `gemini_audit/A2_long.json` | 같은 16뉴런 장문맥(240 tok) 설명 + 사전약정 5+5 문장 | `pro` | 뉴런 ID, 실제 활성, 층 정보 |
| `commitments/v2_commitments_pre.json` + `.sha256` | forward pass **전** 해시 잠금된 5+5 경계 문장 (`measured: false`, SHA-256 `bd44c9520f350c90...`) | - | 측정 전 잠금 |
| `gemini_audit/C_audit_{flash_lite,flash,pro}.json` | `inneratom` 블라인드 감사 30묶음(실제 12 + 재시험 4 + `C0` 4 + `C2b` 15:5 함정 6 + `C4` 무작위 초기화 4) | `flash_lite`, `flash`, `pro` | 제어군 여부, 활성, 뉴런 ID |
| `gemini_audit/C_v1cross_{flash,pro}.json` | Claude v1 `04_packets.json`과 **똑같은 12묶음**(`V01..V12`) 교차 판정 | `flash`, `pro` | 뉴런 ID, Claude v1 판정 |
| `gemini_audit/D_{own,other}_flash.json` | `heldout` 시험 문항 188개에 대한 0–9 모사 채점 (자기 설명 vs 5칸 민 다른 뉴런 설명) | `flash` | 띠 이름(`강/중/아슬아슬/먼`), 실제 활성, 설명 일치 여부 |
