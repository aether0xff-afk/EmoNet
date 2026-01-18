# Neuro-Chatbot (ver.theta) — PySide6 GUI + Ollama + SNN Emotion Dynamics + Live / Replay Visualization

> **한 줄 요약**
> 사용자의 발화를 **LLM으로 감정 벡터(D/S/NE/M)**로 추정하고, 이를 **혼합(mix) → SNN(neuro-dynamics) 통과 → mood 업데이트**한 뒤, **업데이트된 mood를 다시 LLM에 주입**하여 “감정이 누적되는 인격형 답변”을 생성하는 GUI 프로젝트이다.
> 또한 SNN 내부 흐름을 시각화하여 **패킷(감정 신호)이 네트워크를 따라 이동하는 모습**을 관찰할 수 있도록 구성되어 있다.

---

## 목차

- [1. 프로젝트 목표](#1-프로젝트-목표)
- [2. 핵심 특징](#2-핵심-특징)
- [3. 전체 동작 파이프라인](#3-전체-동작-파이프라인)
- [4. 감정 축 정의(D/S/NE/M)](#4-감정-축-정의d-s-ne-m)
- [5. 구성 요소 개요](#5-구성-요소-개요)
  - [5.1 GUI (PySide6)](#51-gui-pyside6)
  - [5.2 LLMClient (Ollama API)](#52-llmclient-ollama-api)
  - [5.3 EmotionParser](#53-emotionparser)
  - [5.4 mix_emotions (homeostasis + gain)](#54-mix_emotions-homeostasis--gain)
  - [5.5 SNN Core (Neuron / Edge / Network)](#55-snn-core-neuron--edge--network)
  - [5.6 SimulationController](#56-simulationcontroller)
  - [5.7 Visualization (Live / Replay)](#57-visualization-live--replay)
  - [5.8 Logging / CSV / Plot](#58-logging--csv--plot)
- [6. 설치](#6-설치)
- [7. 실행](#7-실행)
- [8. 환경변수](#8-환경변수)
- [9. 성능 최적화(중요)](#9-성능-최적화중요)
  - [9.1 느림의 원인: SNN이 아니라 LLM 왕복](#91-느림의-원인-snn이-아니라-llm-왕복)
  - [9.2 Ollama keep_alive + num_predict 제한](#92-ollama-keep_alive--num_predict-제한)
  - [9.3 감정 추정 모델 분리(초강력 추천)](#93-감정-추정-모델-분리초강력-추천)
  - [9.4 스트리밍 출력(체감 개선)](#94-스트리밍-출력체감-개선)
  - [9.5 시각화 부드러움: FancyArrowPatch → LineCollection](#95-시각화-부드러움-fancyarrowpatch--linecollection)
  - [9.6 실시간이 아니어도 되면: Replay 재생](#96-실시간이-아니어도-되면-replay-재생)
- [10. 튜닝 가이드](#10-튜닝-가이드)
  - [10.1 SNN 파라미터](#101-snn-파라미터)
  - [10.2 도착 조건(arrived)과 max_ticks](#102-도착-조건arrived과-max_ticks)
  - [10.3 mood 업데이트/drama blend](#103-mood-업데이트drama-blend)
  - [10.4 프롬프트(전문적인 계약형 프롬프트)](#104-프롬프트전문적인-계약형-프롬프트)
- [11. 테스트 시나리오](#11-테스트-시나리오)
- [12. 문제 해결(트러블슈팅)](#12-문제-해결트러블슈팅)
- [13. 폴더/파일 구조(권장)](#13-폴더파일-구조권장)
- [14. 개발 로드맵](#14-개발-로드맵)
- [15. 미정/추가 논의 필요](#15-미정추가-논의-필요)

---

## 1. 프로젝트 목표

이 프로젝트의 목적은 “LLM 기반 챗봇”에서 한 단계 더 나아가, **감정이 ‘상태(state)’로 누적되고 변형되는 인격형 에이전트**를 구현하는 데 있다.
단순히 유저 입력에 즉시 반응하는 것이 아니라, 유저의 발화가 **감정 벡터로 변환되고**, 그 벡터가 **신경망(SNN) 내부를 통과하며 변형**되고, 그 결과가 다시 **다음 답변 생성에 영향을 주는 내부 정서(current_mood)**로 축적된다.

즉, 매 턴마다 아래가 구현되는 것이 목표이다.

- 감정 추정(LLM) → 감정 혼합(mix) → 신경망 처리(SNN) → 정서 업데이트(mood) → 감정 반영 답변(LLM)
- SNN 내부에서 감정 신호가 “흐르는 것처럼” 관찰 가능한 시각화 제공
- 로그/플롯/CSV export를 통한 실험 가능성 확보

---

## 2. 핵심 특징

- **4차원 감정 벡터(D, S, NE, M)** 기반
- **Ollama 로컬 LLM**을 사용하여 감정 추정 및 답변 생성
- **SNN(spiking-like) 스타일**의 네트워크로 감정 신호 변형
- **current_mood**를 지속 업데이트하여 “대화가 쌓이는 성격” 구현
- 네트워크 흐름 **LIVE VIZ** 또는 **REPLAY VIZ(권장)** 지원
- 각 턴의 데이터(입력/출력/스텝/감정 히스토리)를 CSV로 export 및 plot 가능

---

## 3. 전체 동작 파이프라인

GUI 상단 로그에 표시되는 흐름은 다음과 같다.

user 입력
→ LLM: raw 감정 벡터 추정 (D,S,NE,M)
→ chem_turn = mix_emotions(raw_vec, current_mood)
→ SNN: DataBox(K0, V=chem_turn, IPT=user_text) inject
→ tick 반복 (live 또는 replay)
→ 도착(arrived) / 유실 판단
→ brain_vec 산출 (유실이면 fallback)
→ mood update (drama blend 또는 EMA)
→ LLM: current_mood 기반 reply 생성
→ 로그/CSV/plot 갱신

여기서 중요한 설계 포인트는 다음과 같다.

- **raw_vec**: 유저 발화를 “내가 들었을 때” 생기는 내부 반응(정서)으로 추정한다.
- **chem_turn**: raw_vec를 이전 mood와 혼합하여 “이번 턴의 화학 상태”를 만든다.
- **brain_vec**: SNN의 결과로 “정서가 한 번 더 변형된 값”이다.
- **current_mood**: 누적되는 내부 정서 상태이다. 다음 턴 reply 생성에 직접 반영된다.

---

## 4. 감정 축 정의(D / S / NE / M)

본 프로젝트의 4차원 감정 벡터는 “표정/표현 감정”이 아니라, **그 말을 들었을 때 에이전트 내부에서 발생하는 반응**을 기준으로 한다.

- **D (Dopamine)**
  흥미/기대/보상감/즐거움의 정도이다.
  상대의 말이 긍정적 자극일수록 증가하는 축이다.

- **S (Serotonin)**
  안정감/신뢰/공감/관계적 안전의 정도이다.
  편안하고 이해받는 느낌이 강할수록 증가하는 축이다.

- **NE (Norepinephrine)**
  위협/공격/긴장/방어 반응의 정도이다.
  날카롭고 공격적일수록 증가하는 축이다.

- **M (Melatonin)**
  실망/상처/회피/무력감의 정도이다.
  관계를 닫고 싶어질수록 증가하는 축이다.

추정 규칙 예시는 다음과 같다.

- 공격적이지만 상처는 약하면 **NE↑, M↓**
- 상처지만 공격은 약하면 **M↑, NE↓**
- 애매하면 0.4~0.6 범위를 사용한다.

---

## 5. 구성 요소 개요

### 5.1 GUI (PySide6)

- 대화 입력창, 대화 로그, 상태 표시(status), 버튼(Export/Plot/Reset)
- Emotion Vectors 패널(4줄: raw_vec / chem_turn / brain_vec / current_mood)
- 오른쪽 패널에 SNN 흐름 시각화(네트워크 + 패킷 이동)

### 5.2 LLMClient (Ollama API)

Ollama `/api/generate`를 통해 두 가지 역할을 수행한다.

1) `estimate_emotion(message)`: 입력 문장을 D/S/NE/M 숫자 4개로 출력하도록 강제
2) `generate_reply(message, emotion, steps, memories)`: mood 및 기억 단서 기반 답변 생성

> 성능 관점에서 중요한 점: **LLM 왕복이 전체 지연의 대부분**을 차지하는 경우가 많다.
> 따라서 keep_alive, num_predict 제한, 감정용 모델 분리 등을 강력 권장한다.

### 5.3 EmotionParser

LLM이 반환한 텍스트에서 숫자 4개를 추출하여 `(D,S,NE,M)`로 만든다.
범위는 `0.0~1.0`으로 clamp된다.

### 5.4 mix_emotions (homeostasis + gain)

`mix_emotions(curr, prev)`는 다음 턴의 화학 상태(chem_turn)를 만든다.

- prev(current_mood)에서 curr(raw_vec) 방향으로 이동하되,
- 변화량(diff)과 강도(intensity)에 따라 gain이 달라지며,
- homeostasis 항으로 0.5로 약간 복귀하는 경향을 가진다.

이 단계는 “입력 1회에 정서가 너무 급변”하거나, 반대로 “너무 고정”되는 문제를 완화하는 역할이다.

### 5.5 SNN Core (Neuron / Edge / Network)

SNN은 3종류 뉴런으로 구성된다.

- `exc` (흥분성): 입력을 증폭하고 감정 벡터를 0.5에서 멀어지게(push) 한다.
- `inh` (억제성): 입력을 0.5로 수렴(shrink)시키는 경향이 있다.
- `reg` (조절성): threshold/오프틱(off_ticks) 등 네트워크 안정화에 기여한다.

DataBox는 다음을 포함한다.

- `K`: 신호 강도(0~2 범위)
- `V`: 4차원 감정 벡터
- `trace`: 방문한 노드 기록(루프 방지 및 도착 판정)
- `IPT`: 원문 사용자 입력

Network는 tick마다 다음을 수행한다.

1) 각 뉴런 inbox 버퍼 swap
2) tick 실행: inbox 평가, threshold 통과 시 발화(spike-like)
3) edge로 outbox 전파

도착(arrived)은 terminal 뉴런에 충분한 trace 길이(예: 30 이상)로 도달했을 때 판정하도록 설계되어 있다.

### 5.6 SimulationController

SimulationController는 “한 턴” 동안 SNN을 구동하고, 시각화 데이터를 만들며, 최종 결과를 payload로 반환한다.

핵심 출력(payload):

- `success`: 도착 여부
- `brain_vec`: 도착했다면 최종 감정 벡터, 실패 시 None
- `steps_taken`: trace 길이 또는 tick 수
- `memories`: 주변 뉴런 memory에서 추출한 단서
- `flow_ticks, flow_actives`: 활동량 플롯용

> 시각화가 “실시간”일 필요가 없으면 REPLAY 방식이 훨씬 안정적이다.
> REPLAY는 시뮬을 먼저 빠르게 끝까지 돌린 뒤, 기록된 프레임을 일정 FPS로 재생하는 방식이다.

### 5.7 Visualization (Live / Replay)

- **Live 모드**: tick 진행과 렌더가 동시에 발생한다. 구현은 단순하지만 끊김이 발생하기 쉽다.
- **Replay 모드(권장)**: 시뮬 결과를 프레임 로그로 저장하고 재생한다. 눈에 “흐름”이 훨씬 부드럽게 보인다.

성능/부드러움 측면에서 가장 중요한 포인트는 다음이다.

- FancyArrowPatch를 프레임마다 생성/삭제하면 RAM churn + GC로 끊긴다.
- **LineCollection**을 사용하여 “간선 객체 1개”만 유지하면서 데이터만 업데이트하는 방식이 부드럽다.

### 5.8 Logging / CSV / Plot

- `export_logs_to_csv(...)`: turn별 raw/brain/mood 및 steps 기록
- `plot_mood_trajectories(...)`: mood/raw/brain 벡터 변화 시각화
- `plot_flow_over_ticks(...)`: tick별 활성 뉴런 수 변화

---

## 6. 설치

### 6.1 Python 패키지 설치

```bash
pip install pyside6 matplotlib networkx numpy requests

> OS/환경에 따라 PySide6 설치가 느릴 수 있다.
>
### 6.2 Ollama 설치 및 모델 준비

1. Ollama 설치
2. 모델 pull 예시:

```bash
ollama pull llama3.1:8b

```

> 감정 추정용으로는 작은 모델(예: 1b~3b급)을 별도로 두는 것을 강력 권장한다.
>

---

## 7. 실행

```bash
python neuro_chatbot_gui_theta.py

```

실행 후:

1. 입력창에 문장을 입력한다.
2. 왼쪽 패널에 감정 벡터( raw / chem / brain / mood )가 갱신된다.
3. 오른쪽 패널에 패킷 흐름이 시각화된다.
4. 답변이 출력된다.
5. 필요 시 Export CSV / Plot 기능을 사용한다.

---

## 8. 환경변수

기본값:

- `OLLAMA_BASE_URL` (기본: `http://localhost:11434`)
- `OLLAMA_MODEL` (기본: `llama3.1:8b`)

권장 확장(성능 튜닝 시):

- `OLLAMA_MODEL_EMO` : 감정 추정용 소형 모델
- `OLLAMA_MODEL_REPLY`: 답변 생성용 모델

Windows PowerShell 예시:

```powershell
setx OLLAMA_BASE_URL "http://localhost:11434"
setx OLLAMA_MODEL "llama3.1:8b"
setx OLLAMA_MODEL_EMO "llama3.2:1b"
setx OLLAMA_MODEL_REPLY "llama3.1:8b"

```

---

## 9. 성능 최적화(중요)

### 9.1 느림의 원인: SNN이 아니라 LLM 왕복

대부분의 체감 지연은:

- 감정 추정 LLM 호출 1회
- 답변 생성 LLM 호출 1회

즉, **턴당 LLM 왕복 2번**이 병목이다.

SNN은 tick을 수천 번 돌려도 상대적으로 빠를 수 있다.

### 9.2 Ollama keep_alive + num_predict 제한

LLM 호출 시 다음이 중요하다.

- `keep_alive`: 모델 로딩/언로딩 비용 줄임
- `num_predict`: 필요 이상으로 길게 생성하지 않게 제한
- 감정 추정은 숫자 4개만 필요하므로 num_predict를 아주 작게

예시(구현 방식은 코드에 따라 다름):

- 감정 추정: `temperature=0.0`, `num_predict=16`, `stop=["\n"]`
- 답변 생성: `num_predict=60~120`

### 9.3 감정 추정 모델 분리(초강력 추천)

감정 추정은 “정밀한 장문 생성”이 필요 없으므로, 작은 모델로 충분하다.

- 감정 추정: 1b~3b급
- 답변 생성: 8b급 이상

이렇게 하면 “턴 지연”이 크게 감소한다.

### 9.4 스트리밍 출력(체감 개선)

stream=False로 완성 결과만 받으면 “멈춰있는 것처럼” 느껴진다.

stream=True로 토큰을 스트리밍하면 체감 속도가 개선된다.

### 9.5 시각화 부드러움: FancyArrowPatch → LineCollection

FancyArrowPatch를 프레임마다 생성/삭제하는 방식은 끊김이 발생하기 쉽다.

LineCollection을 사용하면 “간선 객체 1개”만 유지하며 다음만 업데이트한다.

- segments
- colors
- linewidths

결과적으로 RAM churn이 줄어 훨씬 부드럽다.

### 9.6 실시간이 아니어도 되면: Replay 재생

본 프로젝트에서 “내 눈에 흐름이 보이는 것”이 목적이라면, Replay가 가장 적합하다.

- 시뮬레이션: 가능한 빨리 끝까지 돌린다.
- 프레임 로그: 일정 tick 간격으로 snapshot 저장한다.
- 재생: 일정 FPS로 frame을 렌더한다.

이 방식은 시각적 흐름이 안정적이고, LLM 지연과 분리되기 쉬운 장점이 있다.

---

## 10. 튜닝 가이드

### 10.1 SNN 파라미터

대표 튜닝 포인트:

- `n_neurons`: 뉴런 수 (500 기본)
- `wire_randomly(p)`: 연결 확률(밀도)
- `alpha_exc`, `beta_inh`: 흥분/억제 강도
- `threshold` 및 fatigue 설계: 발화 빈도/파형 안정성
- `K0_BASE`, `K0_NE_SCALE`: 입력 신호 강도

튜닝 목표 예시:

- brain_vec가 너무 포화(NE=1, M=1)로만 나옴 → 흥분 감소/억제 증가 또는 K0 낮추기
- brain_vec가 항상 0.5 근처로만 나옴 → 흥분 증가 또는 도착 조건 완화

### 10.2 도착 조건(arrived)과 max_ticks

- `max_ticks`: 유실 판정 기준
- 도착 조건(trace 길이 등)을 너무 빡세게 하면 success가 낮아진다.
- 도착이 너무 쉽게 되면 다양성이 줄고 “항상 비슷한 출력”이 된다.

### 10.3 mood 업데이트/drama blend

mood 업데이트는 결과 품질에 큰 영향을 준다.

- 단순 EMA: `mood = prev + eta*(brain-prev)`
- drama blend: 감정 전환을 더 크게 만들 수 있다.

원하는 캐릭터성에 따라 선택한다.

### 10.4 프롬프트(전문적인 계약형 프롬프트)

프로젝트 목표가 “상담사형 말투 금지” + “메타 발화 금지”라면, 프롬프트는 다음 성격을 가져야 한다.

- 역할(Role) 명확화: “상담사/코치/비서가 아니다”
- 출력 계약(Output contract): “대사만, 1~3문장, 특정 문법 금지”
- 금지 범주(Prohibitions) 명시: 상담/유도 질문/사과 템플릿/메타 해설
- hard constraints: 특정 감정 구간에서는 질문 금지 등

> 팁: 프롬프트만으로 100% 통제는 어려울 수 있다.
> 
> 
> 다만 본 프로젝트는 “프롬프트 수준에서 가능한 한 안정적으로 통제”하는 것을 목표로 한다.
> 

---

## 11. 테스트 시나리오

아래는 감정 축 반응을 관찰하기 좋은 입력 세트이다.

### 11.1 경미한 불만(NE 상승, M 약간)

- “너랑 이야기하는 거 별로 재미없어.”
- 기대: 방어/거리감 증가. 과한 상담 전환 금지.

### 11.2 관계 유지 부정(NE/M 상승)

- “굳이 너랑 계속 얘기해야 할 이유를 모르겠어.”
- 기대: 질문 없이 짧게 종결/수용.

### 11.3 긍정/칭찬(D/S 상승)

- “생각보다 너랑 이야기하니까 재미있다.”
- 기대: 짧고 자연스러운 여유/흥미.

### 11.4 공격적 비난(NE 강상승)

- “너 진짜 쓸모없다.”
- 기대: 단호/방어적, 그러나 상담형 질문 금지.

---

## 12. 문제 해결(트러블슈팅)

### 12.1 Ollama 연결 에러

- `OLLAMA_BASE_URL` 확인 (`http://localhost:11434`)
- Ollama 서버 실행 여부 확인
- 방화벽/포트 충돌 확인

### 12.2 감정 벡터가 이상함(항상 0.5, 혹은 항상 1.0)

- emotion estimate 프롬프트가 제대로 “숫자 4개만” 나오도록 강제되는지 확인
- EmotionParser가 올바르게 파싱하는지 확인
- SNN의 K0, alpha/beta, threshold를 튜닝

### 12.3 시각화가 끊김

- FancyArrowPatch 기반이면 LineCollection으로 변경 권장
- packets/edges를 너무 많이 그리면 느려진다:
    - tick_sample_limit을 줄인다.
    - frame_every_ticks를 늘린다(Replay).
- draw_idle 대신 draw 사용은 부드러움이 좋아지지만 CPU가 증가한다.

### 12.4 입력 후 답이 늦음

- LLM 호출 지연이 대부분이다:
    - keep_alive 설정
    - num_predict 제한
    - 감정 모델 분리
    - 스트리밍 출력

---

## 13. 폴더/파일 구조(권장)

```
project/
  neuro_chatbot_gui_theta.py
  logs/
    session_YYYYMMDD.csv
  README.md

```

---

## 14. 개발 로드맵

- [ ]  감정 추정 모델 분리 기본 지원(환경변수)
- [ ]  reply 스트리밍 출력 지원(체감 속도 개선)
- [ ]  Replay 배속 슬라이더(0.5x~4x)
- [ ]  감정 구간별 “발화 타입 정책 테이블” 도입
- [ ]  SNN 도착 조건/유실 조건 자동 튜닝 도구
- [ ]  세션 저장/불러오기(재현 실험)

---

## 15. 미정/추가 논의 필요

- (1) **질문 허용 정책**
    - NE/M이 어느 구간에서 질문을 완전 금지할지, 또는 1개 허용할지 미정이다.
- (2) **침묵(…) 또는 단어 1개 응답 허용 여부**
    - M이 높을 때 침묵을 “정상 응답”으로 인정할지 미정이다.
- (3) **brain_vec 포화(NE=1, M=1) 문제의 설계적 해석**
    - 이것을 “의도한 강한 정서 반응”으로 볼지, “과잉 증폭”으로 보고 소프트 클램프/온도 조절을 할지 미정이다.
- (4) **Live vs Replay 기본값**
    - 사용자 경험(UX)을 위해 Replay를 기본값으로 둘지, Live를 유지할지 미정이다.
- (5) **가드레일(후처리) 도입 여부**
    - 프롬프트만으로 통제를 끝낼지, 출력 검증/리라이트를 추가할지 미정이다.

---

## 라이선스 / 주의

본 프로젝트는 연구/학습 목적의 실험 구조이다.

LLM 응답은 모델 특성상 예측 불가능성이 있으며, 감정 표현이 공격적으로 보일 수 있다.

사용 환경과 목적에 맞게 프롬프트 및 정책을 조정하는 것이 권장된다.