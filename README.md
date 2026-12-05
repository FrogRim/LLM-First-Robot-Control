# LLM-First Robot Control

졸업논문 프로젝트(2025.09 – 2026.02) 「LLM-First 아키텍처 기반 자연어 명령의 물리 속성 추출 및 로봇 제어 시스템」의 저장소입니다. LLM 출력을 JSON control contract로 제한하고, 같은 시뮬레이션 환경에서 규칙 기반·RL baseline과 비교 평가했습니다.

> Portfolio position: output contract and comparative evaluation (baseline comparison, failure categorization, schema compliance).

## Why This Problem

로봇 제어는 보통 명시적인 파라미터와 규칙을 요구합니다. 하지만 실제 사용자는 “조심히 들어 올려”, “깨지기 쉬운 물체를 옮겨”처럼 자연어로 의도를 전달합니다. 이 프로젝트는 자연어 의도를 설명 텍스트로 끝내지 않고, `grip_force`, `lift_speed`, `safety_margin` 같은 검증 가능한 제어 파라미터로 바꾸는 문제를 다뤘습니다.

## Method

```mermaid
flowchart LR
  A["Natural language instruction"] --> B["Physical property inference"]
  B --> C["JSON control contract"]
  C --> D["Schema / range validation"]
  D --> E["Simulation comparison"]
  E --> F["Task success metrics"]
```

## What I Built

- DROID 공개 데이터 기반 instruction/control dataset 구성
- Qwen2.5-14B QLoRA fine-tuning 실험
- JSON schema 기반 제어 출력 구조화
- 물리 속성 추론 및 affordance 평가 모듈
- Genesis 기반 비교 실험과 Isaac Sim demo path
- 로봇 제어 파라미터를 `grip_force`, `lift_speed`, `density`, `friction` 등으로 매핑
- 실패 사례를 과도한 보수성·재질 중의성 유형으로 분류·분석

## My Role

졸업논문 프로젝트로 데이터 구성, 모델 학습, 출력 schema 설계, 비교 실험, 시뮬레이션 검증을 주도했습니다. 핵심 목표는 “LLM 응답을 설명 텍스트가 아니라 검증 가능한 제어 파라미터”로 만드는 것이었습니다.

## Engineering Decisions

| Decision | Alternatives Considered | Why This Choice | Tradeoff |
| --- | --- | --- | --- |
| JSON control contract | free-form natural language answer | robot control에 필요한 필드/수치 범위를 검증 가능하게 만들기 위해 | 표현 자유도 감소 |
| QLoRA fine-tuning | prompt-only baseline, full fine-tuning | 제한된 자원에서 domain adaptation 실험 가능 | 모델 용량/데이터 품질에 민감 |
| Simulation-first validation | physical robot-only validation | 반복 실험과 실패 분석 비용을 줄이기 위해 | sim-to-real gap은 남음 |
| Physical property inference | direct action label prediction | 명령의 의미를 물체 속성과 affordance로 분해하기 위해 | property annotation/evaluation 설계 필요 |

## AI-Assisted Engineering Record

| Task | How AI Was Used | My Review / Rejection | Verification |
| --- | --- | --- | --- |
| Schema design | control output 후보 필드와 validation rule 후보를 생성하게 함 | 실제 제어에 설명 가능한 필드만 남기고 free-form field는 제외 | JSON parsing / required-field / numeric-range compliance |
| Evaluation planning | baseline 비교와 failure case 분류를 제안하게 함 | task success와 physical inference를 분리해 측정하도록 수정 | metric table below |
| Simulation scripts | Genesis/Isaac demo path의 구조와 edge case를 검토하게 함 | production robot claim으로 과장하지 않고 simulation validation으로 제한 | smoke/integration scripts |
| README synthesis | 논문식 설명을 portfolio evidence 구조로 압축하게 함 | AI가 만든 일반론은 제거하고 decision/tradeoff 중심으로 재작성 | README review |

## Stack

| Area | Stack |
| --- | --- |
| Language model | Qwen2.5-14B, QLoRA |
| Robotics data | DROID dataset, instruction dataset |
| Simulation | Genesis, Isaac Sim demo path |
| Implementation | Python, JSON schema, evaluation scripts |
| Output contract | Structured physical/control parameters |

## Run

```bash
# core module smoke/integration checks
python test_phase2_integration.py

# DROID analysis and conversion path
python droid_dataset_analyzer.py
python droid_to_genesis_pipeline.py
python integrated_droid_llm_pipeline.py
```

Isaac Sim demo path:

```bash
# Isaac Sim 5.1.0 설치 후
cd ~/IsaacSim/_build/linux-x86_64/release/
./python.sh /path/to/isaacSim/demo_portfolio.py
```

## Validation Evidence

| Metric | Result | What it checks |
| --- | ---: | --- |
| Task success | quick test (3 scenarios x 3 runs per method, simulation disabled): LLM-First 5/9 (55.6%), RL 4/9 (44.4%), Rule 3/9 (33.3%) | whether structured control improves task completion in the tested setup (`quick_test_results/comparison_results_20251106_011108.json`, `99ea36f`) |
| Physical-property reasoning | LLM-First 2/3 vs RL 1/3, Rule 1/3 | scenario success in the same quick test (`quick_test_results/comparison_results_20251106_011108.json`, `99ea36f`) |
| Safety margin (glass-cup command, one example) | LLM 1.6 vs Rule 0.7 / RL 0.8 | one command in the same quick test, not a summary metric (`quick_test_results/comparison_results_20251106_011108.json`, `99ea36f`) |
| JSON validity (30-command evaluation set) | 30/30 (100%) for both base and fine-tuned | output is machine-parseable (`base_model_30_results.json`, `finetuned_model_30_results.json`, `99ea36f`) |

## Demo / Screenshots

![Isaac Sim Demo](isaacSim/assets/demo_preview.gif)

## Known Limits

- Results are simulation/evaluation evidence, not a claim of production robot deployment.
- DROID-derived instruction/control mapping quality constrains model quality.
- The success rate is useful as a comparison signal, not a final robotics benchmark.
- Sim-to-real transfer remains future work.
- Several metrics come from small samples (9 runs per method, simulation disabled); they are reported with sample sizes and not claimed as significant.

## Notes

This README compresses the project into the evidence needed for portfolio review. Detailed experiments, scripts, and reports remain in the repository for deeper inspection.
