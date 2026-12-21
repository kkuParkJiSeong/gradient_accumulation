# gradient_accumulation

딥러닝 기말 개인 프로젝트: **숫자 이미지 8장씩으로 32장 배치 학습을 재현할 수 있을까?**

`scikit-learn`의 `load_digits()` 손글씨 숫자 데이터셋(8×8)을 대상으로, 같은 초기 가중치와 샘플 순서에서 아래 세 학습 방식을 비교합니다.

- **A (기준)**: 32장 평균 손실로 매 32장마다 가중치 갱신 (`train_A.py`)
- **B (작은 배치)**: 8장 평균 손실로 매 8장마다 가중치 갱신 (`train_B.py`)
- **C (기울기 누적)**: 8장 평균 손실을 `32 // 8 = 4`로 나누어 4묶음 기울기를 누적한 뒤 매 32장마다 가중치 갱신 (`train_C.py`)

---

## 요구 사항

- **Python**: `>=3.12` (테스트 환경: `3.12.9`)
- **패키지 관리자**: [`uv`](https://docs.astral.sh/uv/)
- **필수 패키지** (`pyproject.toml` / `uv.lock` 기준)
  - `scikit-learn>=1.10.0` (테스트 환경: `1.10.0`)
  - `torch>=2.16.0` (테스트 환경: `2.16.0`)

---

## 프로젝트 구조

```text
gradient_accumulation/
├── .python-version
├── pyproject.toml
├── uv.lock
├── models/                       # 실행 시 생성·저장되는 가중치(.pt) 폴더
│   ├── init_model.pt             # 1_init_model.py 실행 시 생성
│   ├── A_first_32_train.pt       # 첫 32장 처리 직후 가중치
│   ├── B_first_32_train.pt
│   ├── C_first_32_train.pt
│   ├── D_first_32_train.pt
│   ├── model_A.pt                # 5에포크 학습 완료 모델
│   ├── model_B.pt
│   └── model_C.pt
│   └── model_D.pt
└── src/gradient_accumulation/
    ├── data.py                   # load_digits() 전처리·분할
    ├── model.py                  # 모델 구조(64->32->10), LR/MOMENTUM, 모델 저장, 불러오기
    ├── 1_init_model.py           # 초기 가중치 생성 및 init_model.pt 저장
    ├── 2_train.py                # 모델 A, B, C 일괄 실행 및 측정 결과 비교 출력
    ├── train_A.py                # 모델 A
    ├── train_B.py                # 모델 B
    ├── train_C.py                # 모델 C
    ├── train_D.py                # 모델 D
    └── temp.py                   # 보조 학습·검증 스크립트 (첫 32장 비교 및 비트 출력)
```

---

## 환경 설정

### 1. 저장소 클론

```bash
git clone https://github.com/kkuParkJiSeong/gradient_accumulation.git
cd gradient_accumulation
```

### 2. `uv` 설치 (이미 설치되어 있다면 건너뛰기)

`pip`로 설치
  ```bash
  pip install uv
  ```

설치 후 터미널을 새로 열면 `uv` 명령을 인식합니다.

### 3. 가상환경 및 패키지 설치

프로젝트 루트 디렉터리에서 아래 명령을 실행하면 `.python-version`과 `uv.lock` 기준으로 Python `3.12` 가상환경(`.venv`)과 고정된 패키지가 설치됩니다. (Python `3.12`가 없어도 `uv`가 자동으로 내려받아 구성합니다.)

```bash
uv sync
```

> **주의**: `models/` 경로가 상대 경로(`Path("models/")`)로 지정되어 있으므로, 아래 모든 실행 명령은 **프로젝트 루트 디렉터리(`gradient_accumulation/`)**에서 실행하세요.

---

## 실행 방법

### 1. 초기 가중치 저장 (필수 선행 단계)

모델 1개의 초기 가중치를 생성해 `models/init_model.pt`에 저장합니다.

```bash
uv run python src/gradient_accumulation/1_init_model.py
```

### 2. A · B · C 전체 실행 및 결과 비교

저장된 `models/init_model.pt`를 불러와 A·B·C를 각각 5에포크 학습한 뒤, 첫 32장 후 첫 번째 선형 층 가중치 최대 차이(`(W_A - W_B).abs().max()`, `(W_A - W_C).abs().max()`), 총 갱신 횟수, 테스트 정답 수 및 정확도를 출력합니다.

```bash
uv run python src/gradient_accumulation/2_train.py
```

### 3. 개별 실험 단독 실행

`1_init_model.py`로 `models/init_model.pt`를 만든 뒤 각 실험을 따로 실행할 수 있습니다.

```bash
# 실험 A (배치 32장, 매 32장 갱신)
uv run python src/gradient_accumulation/train_A.py

# 실험 B (배치 8장, 매 8장 갱신)
uv run python src/gradient_accumulation/train_B.py

# 실험 C (배치 8장, 손실 / 4 누적, 매 32장 갱신)
uv run python src/gradient_accumulation/train_C.py
```

### 4. 보조 스크립트 (`temp.py`, 선택)

처음 32장 구간만 A·B·C로 실행해 가중치 차이 및 비트 패턴을 확인하는 스크립트입니다 (`models/tmp_model.pt` 생성).

```bash
uv run python src/gradient_accumulation/temp.py
```

---

## 공통 실험 설정

| 항목 | 값 |
| :--- | :--- |
| 데이터셋 | `load_digits()` (8×8, 픽셀 값 `/ 16.0`, 길이 `64` 벡터) |
| 분할 | `train_test_split(train_size=1280, stratify=y, random_state=42, shuffle=True)` |
| 모델 | `Linear(64, 32) → ReLU → Linear(32, 10)` (추가 층·`Softmax` 없음) |
| 손실 함수 | `nn.CrossEntropyLoss()` (기본값 `reduction="mean"`) |
| 옵티마이저 | `SGD` (`lr=0.1`, `momentum=0.0`) |
| 에포크 | `5` (분할 후 셔플 없이 순차 슬라이싱) |
| 평가 | 동일 테스트 데이터 `517`장 (`model.eval()`, `torch.no_grad()`) |





























