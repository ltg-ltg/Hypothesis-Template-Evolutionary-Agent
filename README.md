# Template Evolution Agent

한국 주식(코스피·코스닥) 횡단면 알파를 찾는 LLM 템플릿 진화 에이전트.
LLM이 슬롯이 뚫린 수식 템플릿을 제안하고, 코드가 슬롯을 여러 번 채워 백테스트한 뒤,
알려진 팩터를 빼고도 유의한지를 적합도로 삼아 진화시킨다.

- 최종 채택 방식: **V2B_d** (`config/final.yaml`). 상세 스펙 `docs/final_v2b_d.md`
- 운영 로드맵: `docs/roadmap.md`
- 설계 기록: `DESIGN.md` (초기 설계는 가설 → 템플릿 구조였고, 이전 이름은 Hypothesis-Template Evolutionary Agent)
- 테스트 결과: `docs/test_results.md`, `docs/test_extension.md`

파이썬 패키지 이름은 기존 기록과의 재현성을 위해 `hte`를 유지한다 (`python -m hte.run.method_v2 ...`).
