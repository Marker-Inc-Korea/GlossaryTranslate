# 토크나이저 확장·임베딩 학습 재설계 인수인계서

이 문서는 현재 `Qwen3-30B-A3B` 토크나이저 확장 실험을 다시 설계할 때 참고할 수 있도록, 이전 프로젝트에서 실제로 사용한 방법과 규모, 현재 실험과의 차이, 구현 순서 및 검증 기준을 정리한 기술 인수인계서다.

공개 저장소에 남기는 문서이므로 이전 프로젝트의 비공개 원문, 용어 목록, 내부 경로 및 서버 정보는 포함하지 않는다. 수치와 절차는 재현에 필요한 집계 수준으로만 제시한다.

### 프로젝트 범위

- 이 문서는 기존 embedding-only 파일럿을 사후 수정하거나 덮어쓰기 위한 문서가 아니다.
- 기존 파일럿의 코드·보고서·음성 결과는 재현 가능한 기준선으로 그대로 보존한다.
- 아래 방법은 별도 output 경로와 별도 보고서를 사용하는 후속 `contextual embedding + DoRA` 실험으로 구현한다.
- 패키지의 기본 제공 방식은 계속 weight-free glossary RAG이며, 이 후속 실험도 core dependency로 편입하지 않는다.
- 구현을 시작할 때 `docs/DECISIONS.md`에 새 실험의 목적, trainable 범위, 데이터 누수 방지 원칙을 별도 결정으로 추가한다. 기존 embedding-only 결정 기록은 삭제하지 않는다.

## 1. 먼저 읽어야 할 결론

현재 파일의 **평균 서브토큰 임베딩 초기화 구현은 방향이 맞다.** 문제의 중심은 초기화 공식보다 다음 네 가지다.

1. 학습 문맥이 없는 고립된 `용어 → 대응어` 예제로만 학습했다.
2. 신규 임베딩 행만 갱신하고, 새 토큰을 문장 속에서 해석할 어텐션 계층은 완전히 고정했다.
3. 2,339개 학습 용어쌍으로 3,298개 토큰을 한 번에 추가해 토큰당 문맥 노출이 매우 부족했다.
4. 빈도·문서 빈도·기존 분절 비용·양방향 출현 여부에 따른 우선순위 없이 후보 범위가 넓었다.

따라서 현재 목적함수의 epoch나 SGD 학습률만 조정해서 다시 돌리지 말고, **후보 선별 → 토크나이저 확장 → 문맥형 SFT 구축 → 신규 임베딩과 어텐션 DoRA 공동 학습 → 단계별 비교 평가** 순서로 재설계해야 한다.

현재 공개 파일럿의 부정적 결과는 코드가 실행되지 않았다는 뜻이 아니다. 현재 코드는 “대규모 원시 토큰 추가 + 평균 초기화 + 고립된 용어 매핑 + 임베딩 행만 학습”이라는 제한된 방법을 충실히 시험했고, 그 방법이 이 조건에서 효과적이지 않았음을 보여준다.

## 2. 현재 파일럿과 이전 성공 방식의 차이

| 항목 | 현재 공개 파일럿 | 이전 프로젝트의 실제 방식 |
|---|---:|---:|
| 기반 모델 | Qwen3-30B-A3B | Gemma 계열 약 30.7B dense 모델 |
| 기본 어휘 수 | 151,936 | 262,144 |
| 추가 토큰 수 | 3,298 | 6,866 |
| 후보 선별 | 빈도 1 이상, 원래 2~16개 서브토큰, 최대 256자 | 빈도·문서 출현·분절 절감량을 반영한 점수, 2~32자, 2~16개 서브토큰, 한 글자 제외 |
| 추가 토큰 초기화 | 기존 서브토큰 행의 산술평균 | 동일한 산술평균 방식 |
| 주 학습자료 | 고립된 용어쌍 2,339개 | 번역·요약 문맥형 SFT 302,774건 + 일반 문맥 보강 128,106건 |
| 주 학습 시퀀스 | 최대 96토큰 | 최대 8,192토큰 |
| 학습 대상 | 신규 input/output 임베딩 행만 | 신규 임베딩 행 + LM self-attention q/k/v/o DoRA |
| 옵티마이저 | SGD, LR 0.03 | AdamW, DoRA LR 6e-5, 임베딩 LR 3e-5 |
| 주 학습 epoch | 3 | 단계별 1 epoch |
| 검증자료 | 공개 파일럿 일부 | 별도 검증 4,500건 및 별도 테스트 |

규모를 단순 비교하면 현재는 학습 용어쌍 2,339개당 신규 토큰 3,298개로, **신규 토큰 하나당 학습 용어쌍이 평균 0.71개**에 불과하다. 3 epoch의 전체 처리 예제 7,017개를 기준으로 해도 신규 토큰 하나당 평균 2.13회 수준이다. 실제 출현은 불균등하므로 저빈도 토큰의 노출은 더 적다.

이전 방식은 주 문맥 학습 302,774건을 6,866개 신규 토큰과 함께 사용했다. 이는 단순 비율상 신규 토큰 하나당 약 44.1개 문맥 행이다. 이후 임베딩을 고정하고 128,106건의 일반 문맥을 추가로 학습해 어텐션을 보정했다. 두 수치는 데이터 구조가 달라 완전히 동일한 비교는 아니지만, 현재 파일럿이 문맥 노출 측면에서 지나치게 희소하다는 판단에는 충분하다.

## 3. 이전 프로젝트에서 사용한 전체 파이프라인

```text
학습 분할에서만 용어 통계 수집
  → 후보 정규화·중복 제거
  → 빈도/분절 비용 기반 점수화
  → 제한된 수의 신규 토큰 선정
  → 원 토크나이저 기준 서브토큰 ID 기록
  → 토크나이저 확장
  → 원 서브토큰 임베딩 평균으로 신규 행 초기화
  → 문맥형 번역·요약 SFT 구축
  → 신규 임베딩 + q/k/v/o DoRA 공동 학습
  → 일반 문맥 replay에서 임베딩 고정, DoRA 추가 보정
  → base / expanded_init / trained 비교
  → tokenizer·adapter·manifest·평가 결과 함께 보존
```

중요한 점은 토크나이저 확장과 임베딩 초기화가 독립적인 마법 기법이 아니라는 것이다. 새 토큰을 하나의 벡터로 압축하면 기존의 여러 서브토큰이 가졌던 위치·조합 정보가 사라진다. 평균 초기화는 시작점을 제공할 뿐이며, 모델이 문장 안에서 그 벡터를 제대로 사용하도록 어텐션과 함께 재학습해야 한다.

## 4. 신규 토큰 후보 선정 방법

### 4.1 데이터 누수 방지

- 후보 빈도와 문서 빈도는 **학습 분할에서만** 계산한다.
- validation/test의 용어가 학습 후보 선정을 결정하면 안 된다.
- 같은 문서에서 파생된 문장·단락은 동일한 split에 둔다.
- 평가 시에는 `seen term`과 `unseen term`을 구분해 보고한다.

### 4.2 정규화와 기본 필터

이전 프로젝트의 실제 필터는 다음과 같았다.

- 앞뒤 공백 제거 및 연속 공백 하나로 정규화
- 이미 기본 vocabulary에 정확히 존재하는 문자열 제외
- 한 글자 토큰 제외
- 문자 길이 2~32
- 기존 토크나이저 분절 수 2~16
- 빈도 하한 적용
  - 고난도 우선군: 최소 2회
  - 일반 고빈도군: 최소 10회
- 중복 문자열은 하나로 병합하고 빈도·문서 빈도·출현 side를 합산

현재 코드의 `len(text) <= 256`, `min_frequency=1`은 범위가 너무 넓다. 길이가 긴 구절 전체를 단일 토큰으로 만들면 토크나이저의 부분 일치 동작과 일반화가 불안정해질 수 있다.

### 4.3 후보 점수

이전 프로젝트는 아래 점수로 후보를 정렬했다.

```python
token_saving = old_subtoken_count - 1
side_bonus = 1.10 if term_seen_on_both_source_and_target_side else 1.0
score = (
    log1p(term_count)
    * (1.0 + token_saving)
    * sqrt(min(character_length, 12))
    * side_bonus
)
```

의도는 다음과 같다.

- 자주 등장할수록 우선한다.
- 현재 토크나이저가 많은 조각으로 나누는 용어를 우선한다.
- 지나치게 짧은 문자열보다 실제 용어 형태를 우선한다.
- 원문과 번역문 양쪽에서 관찰된 표현에 소폭 가점을 준다.

실제 선정 규모는 다음 두 묶음이었다.

- 고난도 우선군 2,770개
- 일반 고빈도군 4,096개
- 합계 6,866개

이 숫자를 현재 프로젝트에 그대로 복사하면 안 된다. 당시에는 수십만 건의 문맥형 학습자료가 있었다. 현재 2,339개 용어쌍만으로 시작한다면 먼저 **64 / 128 / 256 / 512개 tier**를 만들고 작은 tier가 검증을 통과할 때만 확장한다.

### 4.4 후보 산출물 형식

각 후보는 최소한 아래 정보를 가진 JSONL로 남긴다.

```json
{"token":"<term>","count":25,"doc_count":12,"sides":["src","trans"],"char_len":4,"old_subtoken_count":5,"old_subtoken_ids":[1,2,3,4,5],"token_saving":4,"score":99.0}
```

실제 문자열은 공개 가능한 데이터에서만 커밋한다. 비공개 용어가 포함되면 목록 자체는 커밋하지 않고 집계·해시·생성 절차만 남긴다.

## 5. 토크나이저 확장과 초기 임베딩

### 5.1 기준 구현

이전 프로젝트의 `AddedToken` 설정은 다음과 같았다.

```python
AddedToken(
    token,
    single_word=False,
    lstrip=False,
    rstrip=False,
    normalized=False,
)
```

Qwen 토크나이저에서 동일 설정이 항상 최선이라는 뜻은 아니다. 다만 현재 코드가 ASCII 문자열에 자동으로 `single_word=True`를 부여하는 것은 이전 방식과 다르다. 다음 회귀 시험을 통과한 설정을 사용해야 한다.

- 단독 문자열이 정확히 신규 ID 하나로 인코딩되는가
- 문장 처음·중간·끝에서 기대한 위치에 매칭되는가
- 괄호·쉼표·하이픈·복합어 내부에서 과잉 매칭되지 않는가
- 공백 접두 토큰을 사용하는 언어에서 주변 공백이 사라지지 않는가
- 대소문자 및 Unicode 정규화가 의도치 않게 달라지지 않는가

### 5.2 초기화 계획을 먼저 저장

토크나이저를 확장하기 전에 기본 토크나이저로 각 후보의 원래 분절 ID를 계산해 저장한다.

```json
{"token":"<term>","new_id":262144,"old_subtoken_ids":[101,202,303],"old_subtoken_count":3}
```

이 파일이 초기화의 source of truth다. 다음 항목을 manifest에 함께 저장한다.

- base model ID와 immutable revision
- 원 vocabulary 크기와 확장 vocabulary 크기
- 후보 파일 SHA-256
- 초기화 계획 SHA-256
- 추가 요청 수와 실제 추가 수
- tokenizer 파일 SHA-256

### 5.3 임베딩 초기화 공식

신규 토큰 `t`의 기본 토크나이저 분절 ID가 `s_1 ... s_n`이면 다음과 같이 초기화한다.

```python
E_in[t] = mean(E_in[s_1], ..., E_in[s_n])

if output_embeddings_are_not_tied:
    E_out[t] = mean(E_out[s_1], ..., E_out[s_n])
```

구현 순서는 다음과 같다.

1. 원 모델과 원 토크나이저를 로드한다.
2. 토크나이저에 선정 토큰만 추가한다.
3. `resize_token_embeddings(new_vocab_size, mean_resizing=False)`를 호출한다.
4. 저장한 원 서브토큰 ID로 input 신규 행을 평균 초기화한다.
5. output embedding이 input과 공유되지 않을 때만 output 신규 행도 따로 초기화한다.
6. 모든 신규 토큰에 대해 `encode(token) == [new_id]`를 검증한다.
7. 초기화하지 못한 토큰이 하나라도 있으면 학습을 시작하지 않는다.

현재 `train_embeddings.py`의 이 부분은 이미 위 원칙을 대체로 충족한다. 재설계 시 보존해야 한다.

## 6. 학습자료는 반드시 문맥형이어야 한다

### 6.1 사용해야 하는 예제 형태

고립된 아래 형태만으로는 부족하다.

```text
Source term: X
Preferred target term: Y
```

주 학습은 실제 문장 또는 문서 문맥을 가진 번역·요약 예제로 구성해야 한다.

```json
{
  "id": "stable-source-id",
  "task": "translation",
  "messages": [
    {"role": "system", "content": "translation instruction"},
    {"role": "user", "content": "source sentence or document"},
    {"role": "assistant", "content": "target translation"}
  ],
  "matched_new_token_ids": [262144],
  "source_document_id": "grouped-split-key"
}
```

- loss는 assistant 답변 토큰에만 적용한다.
- 원문에 선정 신규 토큰이 실제로 등장하는 문맥을 우선한다.
- 정답 번역에는 해당 용어의 문맥상 올바른 표현이 포함되어야 한다.
- 동일 문장 템플릿을 용어만 바꿔 대량 복제하지 않는다.
- 일반 번역 품질을 보존할 replay 문맥도 섞는다.
- 요약을 함께 학습한다면 번역과 task를 명시적으로 구분하고 task 비율 또는 loss weight를 기록한다.

### 6.2 이전 프로젝트의 학습 규모

이전 프로젝트에서는 다음 규모를 사용했다.

- 전체 문맥형 학습자료: 430,880건
  - 번역 363,313건
  - 요약 67,567건
- 별도 검증자료: 4,500건
- 1단계 주 학습: 302,774건
  - 번역 249,508건
  - 요약 53,266건
- 2단계 일반 문맥 보강: 128,106건
- 최대 길이: 8,192토큰

1단계에서는 신규 임베딩과 DoRA를 함께 학습했다. 2단계에서는 신규 임베딩을 고정하고 DoRA만 추가 학습해, 용어 중심 학습 뒤 일반 문맥 처리 능력을 보정했다.

현재 프로젝트는 같은 규모를 요구하지 않는다. 다만 신규 토큰마다 여러 개의 서로 다른 문맥을 확보하지 못한다면 토큰 수를 줄여야 한다. 최소한 다음 통계를 후보별로 산출한다.

- train 문맥 행 수
- 서로 다른 문서 수
- 원문 출현 수
- 정답 출현 수
- 언어 방향별 출현 수
- 평균·최대 시퀀스 길이

문맥 행이 거의 없는 후보는 추가하지 말고 prompt-time glossary RAG로 처리한다.

## 7. 학습 대상과 하이퍼파라미터

### 7.1 이전 프로젝트의 실제 학습 대상

다음 두 종류만 학습했다.

1. 신규 토큰의 input/output embedding 행
2. 언어모델 self-attention의 `q_proj`, `k_proj`, `v_proj`, `o_proj` DoRA

이전 설정은 다음과 같다.

```python
LoraConfig(
    use_dora=True,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    trainable_token_indices=new_token_ids,
)
```

실제 학습 파라미터 규모는 다음과 같았다.

- 신규 임베딩: 36,911,616개 파라미터
  - `6,866 × hidden_size 5,376`
- DoRA adapter: 46,341,120개 파라미터

### 7.2 이전 프로젝트의 실제 최적화 설정

- precision: BF16
- optimizer: AdamW
- DoRA learning rate: `6e-5`
- 신규 임베딩 learning rate: `3e-5`
- scheduler: cosine with minimum LR ratio 0.15
- warmup ratio: 0.03
- effective batch size: 16
- gradient checkpointing 사용
- 주 학습 1 epoch
- 최대 길이 8,192

이 값은 Qwen3-30B-A3B의 정답 하이퍼파라미터가 아니라 **재현 가능한 시작점**이다. 현재의 SGD `0.03`은 이전 방식보다 임베딩 LR이 1,000배 높으며, 짧은 고립 예제와 결합돼 과도한 국소 이동을 만들 수 있다. 데이터와 학습 대상을 먼저 바꾼 후 작은 사전 선언형 sweep으로 결정한다.

권장 첫 파일럿은 다음처럼 좁게 둔다.

| 항목 | 첫 파일럿 권장 범위 |
|---|---|
| 신규 토큰 tier | 64 또는 128 |
| context length | 데이터 분포를 보고 1,024~4,096부터 시작 |
| epoch | 1 |
| DoRA LR | 3e-5 또는 6e-5 |
| embedding LR | 1e-5 또는 3e-5 |
| DoRA rank | 8 또는 16 |
| target modules | q/k/v/o만 |
| optimizer | AdamW |

평가 결과를 본 뒤 같은 run의 epoch만 늘리는 방식은 피한다. 모든 설정은 실행 전에 run manifest에 고정하고, 변경된 설정은 새로운 output 경로와 run ID를 사용한다.

### 7.3 Qwen3-30B-A3B에서 반드시 확인할 사항

Qwen3-30B-A3B는 MoE 모델이므로 Gemma의 module regex를 그대로 복사하면 안 된다.

1. `named_modules()`로 실제 self-attention q/k/v/o 이름을 출력한다.
2. target regex가 매칭한 전체 모듈 수와 첫 20개 이름을 manifest에 기록한다.
3. 첫 실험에서는 router, gate, expert MLP 및 shared expert를 target에서 제외한다.
4. vision 계층 또는 다른 보조 계층이 있다면 제외한다.
5. input/output embedding이 tied인지 `data_ptr()`와 config로 모두 확인한다.
6. `trainable_token_indices`가 해당 PEFT·Transformers 버전과 Qwen 구조에서 실제로 신규 행만 학습하는지 gradient test로 증명한다.

예시 점검 코드는 다음과 같다.

```python
targets = []
for name, module in model.named_modules():
    if name.endswith(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")):
        targets.append(name)

assert targets, "No language-model attention targets matched"
assert not any("expert" in name or "router" in name or "gate" in name for name in targets)
```

## 8. 단계별 구현 계획

### 단계 A — 후보 감사, GPU 불필요

1. train split에서 용어 빈도·문서 빈도·side를 다시 계산한다.
2. 길이 2~32, 분절 2~16, 최소 빈도 필터를 적용한다.
3. 위 점수로 전체 후보를 정렬한다.
4. 64/128/256/512 tier 파일을 만든다.
5. 각 tier의 토큰 절감량, 언어, 문자 길이, 문맥 수 분포를 보고서로 만든다.

**중단 조건:** 64개 tier조차 후보당 서로 다른 문맥을 충분히 확보하지 못하면 tokenizer expansion을 보류하고 기존 glossary RAG만 유지한다.

### 단계 B — 초기화만 한 모델 검증

1. 64 또는 128개만 추가한다.
2. 평균 서브토큰 방식으로 초기화한다.
3. 학습 없이 `base`와 `expanded_init`을 같은 데이터·prompt·decode 설정으로 비교한다.
4. 단어 경계와 round-trip 회귀 시험을 실행한다.

`expanded_init`은 최종 품질 모델이 아니라 초기화 안전성 진단이다. 다만 현재처럼 용어 성공률이 20~70%p 이상 무너지면 그대로 학습 규모를 늘리지 않는다. 토큰 경계, 후보 길이 및 token tier를 먼저 줄여 원인을 분리한다.

### 단계 C — 소규모 문맥형 공동 학습

1. 선택한 토큰이 들어간 실제 병렬 문맥을 train에 구축한다.
2. 일반 번역 replay 문맥을 함께 넣는다.
3. 신규 임베딩과 q/k/v/o DoRA를 공동 학습한다.
4. 1 epoch 후 별도 validation을 평가한다.
5. base / expanded_init / contextual_trained 세 변형을 비교한다.

### 단계 D — 일반 문맥 보강

용어 중심 공동 학습이 통과한 뒤에만 실행한다.

1. 신규 임베딩을 고정한다.
2. 용어 비중이 낮은 일반 문맥으로 DoRA를 추가 학습한다.
3. 용어 정확도와 일반 번역 품질의 균형을 다시 평가한다.

### 단계 E — 단계적 확대

- 64 → 128 → 256 → 512 순서로만 확대한다.
- 각 단계는 독립 run으로 관리한다.
- 작은 tier가 검증 기준을 만족하지 못하면 큰 tier를 실행하지 않는다.
- 3,298개 전체를 한 번에 다시 추가하지 않는다.

## 9. 필수 검증 항목

### 9.1 토크나이저 검증

- 모든 신규 토큰의 `encode(token) == [new_id]`
- 모든 new ID가 기존 vocabulary 끝 이후에 연속 배치되는지 확인
- 같은 tokenizer를 save/load한 뒤 ID가 동일한지 확인
- 일반 문장 샘플의 기존 토큰화가 신규 문자열 주변을 제외하고 유지되는지 확인
- Unicode NFC/NFKC, 공백, 문장부호, 대소문자 회귀 시험
- 후보 수, 실제 추가 수, init plan 수가 모두 같은지 확인

### 9.2 초기화 검증

- 각 신규 input 행이 원 서브토큰 input 행 평균과 허용오차 내 동일
- untied output이면 output 행도 동일 검증
- 원 vocabulary 행의 hash 또는 표본 값이 초기화 전후 동일
- 초기화 누락 0건
- NaN/Inf 0건

### 9.3 학습 범위 검증

학습 시작 전에 `requires_grad=True` 파라미터의 이름·shape·개수를 저장한다.

- 신규 token delta 또는 신규 행
- q/k/v/o DoRA 파라미터
- 그 외 trainable 파라미터 0개

첫 optimizer step 직후 다음을 확인한다.

- 선정 신규 행 gradient norm > 0
- 표본 기존 embedding 행 변화 = 0
- q/k/v/o DoRA gradient norm > 0
- router/expert/base attention weight 변화 = 0

### 9.4 품질 비교 조건

다음 여섯 조건을 동일 레코드로 비교한다.

| 모델 변형 | glossary prompt 없음 | 올바른 glossary prompt 있음 |
|---|---:|---:|
| base | 필수 | 필수 |
| expanded_init | 필수 | 필수 |
| contextual_trained | 필수 | 필수 |

가능하면 잘못된/random glossary 조건도 유지해 prompt 의존성을 분리한다.

측정 항목:

- corpus BLEU
- chrF
- 용어 성공률
- 신규 토큰 포함 문장과 미포함 문장의 성능 분리
- seen term과 unseen term 분리
- 일반 번역 replay 세트의 품질
- 생성 지연시간과 peak GPU memory
- paired bootstrap 95% confidence interval

### 9.5 확대 통과 기준

정확한 허용치는 연구 목적에 맞춰 실행 전에 선언하되, 최소 원칙은 다음과 같다.

- `contextual_trained`가 `expanded_init`보다 용어 성공률과 일반 품질을 회복해야 한다.
- 올바른 glossary prompt 조건에서 base보다 용어 성공률이 악화되면 확대하지 않는다.
- 일반 문장 BLEU/chrF의 하락이 paired confidence interval 기준으로 명확하면 확대하지 않는다.
- 용어 성공률 개선이 특정 언어·도메인 하나에만 있고 나머지가 악화되면 전체 성공으로 판단하지 않는다.
- tokenizer expansion의 효과와 prompt-time glossary RAG의 효과를 별도로 보고한다.

## 10. 이전 프로젝트 결과를 해석하는 범위

이전 프로젝트에서는 별도 전문가 평가 세트에서 다음 변화가 관찰됐다.

- 번역 BLEU: 43.3711 → 45.1417
- 번역 BERTScore F1: 93.2618% → 93.5303%
- 요약 ROUGE-L F1: 28.7860% → 32.1080%
- 요약 BERTScore F1: 90.0716% → 90.7895%

최종 모델에 prompt-time 용어사전 문맥을 함께 제공했을 때는 다음 변화가 추가로 관찰됐다.

- 번역 BLEU: 45.1417 → 46.5197
- 요약 ROUGE-L F1: 32.1080% → 32.8434%

이 수치는 “평균 임베딩 초기화만 하면 성능이 오른다”는 증거가 아니다. **선별된 신규 토큰 + 문맥형 SFT + 신규 임베딩 학습 + 어텐션 DoRA + 일반 문맥 보강 + 추론 시 glossary context**를 결합한 특정 프로젝트의 결과다. Qwen 프로젝트에서 같은 수치를 기대하거나 성공 기준으로 복사하면 안 된다.

## 11. 현재 코드에서 보존할 부분과 교체할 부분

### 보존할 부분

- immutable model revision 요구
- Slurm을 통한 GPU 실행
- base / expanded_init / expanded_trained 구분
- 평균 서브토큰 input/output 초기화
- tokenizer round-trip 검증
- 기존 embedding 행 변화 점검
- 원시 결과와 학습 weight를 Git에서 제외하는 경계
- aggregate report와 reproducibility hash 기록

### 교체하거나 확장할 부분

- `candidate_old_ids`를 단순 정렬하지 말고 별도 후보 점수 산출 단계로 교체
- 기본 `min_frequency=1`을 그대로 사용하지 않기
- 256자 구절 허용을 2~32자 중심의 용어 후보로 제한
- `_training_text()`의 고립된 용어 매핑을 문맥형 translation SFT로 교체
- embedding-only SGD를 신규 임베딩 + q/k/v/o DoRA AdamW로 교체
- 단일 LR 대신 adapter와 embedding optimizer group 분리
- 96토큰 고정 대신 실제 문맥 길이 분포에 맞춘 max length 사용
- 학습·검증·테스트를 문서 ID 기준으로 분리
- 후보별 context coverage 보고서 추가
- 3,298개 일괄 실험 대신 64/128/256/512 단계적 실험 추가

## 12. 구현 시 필요한 산출물

각 run은 최소 다음 파일을 남겨야 한다.

```text
run_dir/
├── run_manifest.json
├── candidate_summary.json
├── selected_candidates.jsonl
├── tokenizer/
├── embedding_init_plan.jsonl
├── train_data_manifest.json
├── trainable_parameters.json
├── training_metrics.json
├── evaluation_predictions/      # Git 제외 가능
├── evaluation_summary.json
└── report.md
```

`run_manifest.json` 필수 항목:

- Git commit
- model ID와 exact revision
- tokenizer 및 candidate hash
- dataset 파일별 hash와 split 정책
- 신규 토큰 수와 원/확장 vocabulary 크기
- AddedToken 옵션
- 초기화 방법
- trainable module 이름과 파라미터 수
- optimizer group별 LR
- epoch, effective batch size, max length, seed
- Slurm job ID, GPU 모델, 라이브러리 버전
- output artifact hash

## 13. 하지 말아야 할 것

- 용어집의 source와 target 문자열을 거의 전부 신규 토큰으로 추가하지 않는다.
- 최소 빈도 1인 후보 수천 개를 한 번에 학습하지 않는다.
- 고립된 용어 매핑만 학습하고 이전 문맥형 방식과 동등하다고 표현하지 않는다.
- 임베딩 행만 학습한 뒤 어텐션이 새 토큰 의미를 자동으로 이해할 것이라 가정하지 않는다.
- 현재 부정적 결과를 보고 같은 목적함수에서 epoch 또는 LR만 늘리지 않는다.
- evaluation reference 또는 test 용어 통계를 후보 선정에 사용하지 않는다.
- tokenizer와 모델 weight를 서로 다른 run에서 섞지 않는다.
- 작은 tier가 실패했는데 더 큰 tier로 바로 확장하지 않는다.
- tokenizer expansion을 glossary RAG의 대체재로 취급하지 않는다.

## 14. 다음 담당자가 바로 수행할 작업

1. 현재 3,298개 후보에 대해 빈도·문서 빈도·문자 길이·기존 분절 수·점수를 다시 계산한다.
2. 64/128/256/512 tier와 후보 coverage 보고서를 만든다.
3. tokenizer 경계 회귀 시험을 추가하고 `single_word` 정책을 데이터로 결정한다.
4. 평가 데이터와 겹치지 않는 문맥형 병렬 train 데이터를 구축한다.
5. Qwen3 MoE에서 LM q/k/v/o 모듈만 선택하는 DoRA target 검증을 작성한다.
6. 신규 embedding row와 DoRA만 trainable인지 자동 시험을 만든다.
7. 64 또는 128개 tier로 1 epoch 파일럿을 Slurm 제출한다.
8. base / expanded_init / contextual_trained × no-term/proper 조건을 평가한다.
9. 확대 기준을 통과한 경우에만 다음 tier로 이동한다.

최우선 작업은 “기존 embedding-only run을 더 오래 돌리는 것”이 아니라 **후보 수를 줄이고 문맥형 공동 학습 파이프라인을 만드는 것**이다.
