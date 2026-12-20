# Pandora

**Joint Operating Envelopes with Federated Prediction for Open RAN xApp Coordination**

[English](README.md) · [논문과 코드 대응표](docs/paper-to-code.md) · [실험 설정](docs/reproducibility.md) · [외부 RAN 연동](docs/integration.md) · [테스트](docs/validation.md)

Pandora는 자원 할당, 트래픽 분배, QoS 제어를 담당하는 xApp의 제안을 무선 스케줄러에 전달하기 전에 조정합니다. 사이트별 예측기로 허용 가능한 명령의 결합 영역인 운영 영역(operating envelope)을 추정합니다. 각 슬롯에서 제안의 변경 비용을 최소화하고, 현재 상태에서의 위험과 실제 전달 결과를 확인합니다.

저장소에는 학습 및 제어 코드, Python 분석 시뮬레이터와 외부 프로세스 연동 예제가 있습니다. 논문 실험에 사용한 ns-3.38/ns-O-RAN 전용 콜백과 QuaDRiGa 채널 트레이스는 별도로 필요합니다. 여기서 생성하는 결과는 합성 채널과 패킷 묶음 단위의 서비스 모델을 사용한 실행값입니다.

## 빠른 실행

Python 3.10 이상을 사용합니다. 저장소 최상위 디렉터리에서 가상 환경을 활성화하고 다음 명령을 실행합니다. 실행마다 새 출력 경로를 지정합니다.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pandora run --config configs/smoke.yaml --output runs/first
python examples/external_loop.py --run runs/first --output runs/first-audit.jsonl
```

기본 실행은 Independent, GO-HP, Pandora를 비교합니다. `summary.csv`에서 처리량, 지연, SLA 위반율과 실행 시간을 확인할 수 있습니다. `diagnostics.json`은 사이트별 예측 지표와 후보 통과, 보정, 대체 명령 사용 현황을 보여 줍니다. 마지막 명령은 외부 프로세스에서 실행 명령을 전달하고 그 결과를 확인합니다.

## 논문 설정으로 실행

```bash
pandora run --config configs/paper.yaml --seeds 0 --repetitions 1 --output runs/one-seed
pandora ablate --config configs/smoke.yaml --output runs/ablations
pandora sweep --config configs/smoke.yaml --parameter weights --output runs/weights
pandora sweep --config configs/smoke.yaml --parameter correction_budget --output runs/budget
```

- [논문 설정](configs/paper.yaml)은 4개 사이트에 각각 2개 셀과 단말 20개를 둡니다. 관측값 265개와 명령 63개를 결합해 328차원 예측기 입력을 구성합니다. QoS 우선순위는 슬라이스별로 하나씩 총 3개입니다.
- 학습 중 60슬롯마다 누적 데이터를 사용해 공유 모델을 갱신합니다. 평가 중에는 모델과 보정값을 고정하고 30슬롯마다 운영 영역을 다시 구성합니다.
- 600슬롯 중 처음 240슬롯은 준비 구간입니다. 20개 시드의 평가 구간을 합치면 기법별로 반복당 28,800개의 사이트·슬롯 표본이 생깁니다. 반복별로 B10 처리량과 W10 지연을 구하고 반복 단위로 부트스트랩합니다.
- 첫 명령은 시드 하나로 한 번만 실행합니다. 두 옵션을 생략하면 20개 시드를 50회 반복하므로 시간과 저장 공간이 많이 필요합니다. 한 번만 실행한 경우 신뢰구간은 비워 둡니다.
- 기본 분석 환경은 같은 사이트와 시드에서 이동 경로를 공유하고 에피소드별로 트래픽과 채널 페이딩을 따로 생성합니다. `simulation.independent_routes`를 `true`로 바꾸면 에피소드마다 다른 이동 경로를 사용합니다. 이때 보정 데이터에서 멀어진 입력은 대체 명령을 유발할 수 있습니다.

기존 버전과 명령 차원이 달라 이전 체크포인트는 재학습해야 합니다. 새 체크포인트는 학습 당시의 보정 파일과 함께 사용합니다. 비교 기법과 세부 가정은 [구현 대응표](docs/paper-to-code.md)를 참고하세요.
