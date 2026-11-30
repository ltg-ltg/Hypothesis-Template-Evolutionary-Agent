# 에이전트·운영 시각화 UI

FastAPI(읽기 전용 API) + React/Vite. `artifacts/`와 `{data_root}/logs`만 읽는다. 쓰기·신호 계산은 하지 않는다.

## 실행

```bash
# 화면까지 한 번에 (ui/dist를 빌드해 둔 경우)
cd ui && npm install && npm run build && cd ..
python -m hte.api                    # http://127.0.0.1:8765

# 개발 (화면 고치면 바로 반영)
python -m hte.api --reload           # API 8765
cd ui && npm run dev                 # http://127.0.0.1:5173 (/api → 8765 프록시)
```

`127.0.0.1`에만 열린다 (인증 없음). 예약 작업 상태는 이 PC의 작업 스케줄러에서 읽는다.

## 화면 (1차)

| 화면 | 내용 | API |
|---|---|---|
| 운영 홈 `/` | 예약 작업 3개 상태, 데이터 최신일, 트랙 A·B 판정 진행·누적 성과, 최근 로그 | `/api/status`, `/api/forward/{A,B}/performance` |
| 전진 성과 `/forward` | 트랙 전환, 주별 순초과 막대·누적선, 기록 표, 주별 보유 종목 | `/api/forward/{track}/records[/{date}]`, `/performance` |
| 실행 탐색 `/runs`, `/runs/{id}` | 실행 목록, 템플릿 적합도·최고값 추이, t 원 신호 vs 팩터 제거 산점도, 계보 트리(React Flow + dagre), 템플릿 상세(채우기·LLM 근거·연도별), 라운드별 연산 구성·다양성 | `/api/runs`, `/api/runs/{id}/lineage`, `/trials`, `/diversity`, `/templates/{tid}` |

- 계보 트리: 노드 테두리 색 = 연산(init·mutate·crossover·inject·local), 초록 테두리 = 최종 선택, 주황 = 선택 단계 탈락
  (템플릿 문자열로 선택 파일과 연결). 부모 관계는 v2 실행(`V2*`, 발굴 배치 `D*`)에만 있다.
- 성과는 `hte.run.forward_perf`가 쓴 `artifacts/forward_perf/{트랙}/`를 그대로 읽는다 (주간 실행 끝에 갱신).

## 2차 (예정)

후보 풀(현재·제거·편입 타임라인), 발굴 배치(단계별 후보 수 흐름도), LLM 호출 뷰어(프롬프트·응답). 템플릿 → 그 템플릿을 만든
LLM 호출 연결은 지금 기록에 직접 키가 없어 확인이 필요하다.

## 메모

- `openapi-typescript`는 TypeScript 7과 충돌해 쓰지 않는다. 응답 타입은 `ui/src/api.ts`에 손으로 맞춘다.
- 번들이 큰 편이다 (ECharts). 로컬 전용이라 그대로 둔다.
