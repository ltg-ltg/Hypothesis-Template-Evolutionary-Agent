"""LLM 클라이언트 (OpenAI 호환 chat completions).

    llm = LLM.from_config(role="primary", run_id="b_s0")
    text = llm.chat([{"role": "user", "content": "..."}], json_schema=SCHEMA)
    llm.totals     # 호출 수, 토큰, 비용(USD), 시간

호출마다 artifacts/llm_calls/{run_id}.jsonl에 모델·토큰·비용·지연을 남긴다 (프롬프트·응답 원문 포함).
LLM 호출 비용은 평가 횟수와 별도로 보고한다 (DESIGN 실험 계획).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from ..config import ROOT, load_yaml

CALLS_DIR = ROOT / "artifacts" / "llm_calls"


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, model: str, base_url: str, api_key: str, defaults: dict, run_id: str | None = None,
                 log_dir: Path | None = None, provider: dict | None = None):
        self.model, self.base_url, self.api_key, self.defaults = model, base_url.rstrip("/"), api_key, defaults
        self.provider = provider
        self.run_id = run_id
        self.log_path = (log_dir or CALLS_DIR) / f"{run_id}.jsonl" if run_id else None
        self.totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "seconds": 0.0}

    @classmethod
    def from_config(cls, role: str = "primary", model: str | None = None, run_id: str | None = None) -> "LLM":
        cfg = load_yaml("llm.yaml")
        load_dotenv(ROOT / ".env")
        key = os.environ.get(cfg["api_key_env"])
        if not key:
            raise LLMError(f".env에 {cfg['api_key_env']}가 없다")
        model = model or cfg["models"][role]
        return cls(model, cfg["base_url"], key, cfg["defaults"], run_id,
                   provider=(cfg.get("providers") or {}).get(model))

    replay_on: bool = False
    _replay: list = []
    replay_stats: dict = {}

    def load_replay(self, path) -> int:
        """v3 공통 초기화: 기준 실행의 호출 기록(artifacts/llm_calls/*.jsonl)에서 빈 응답을 뺀 응답들을 순서대로 쌓는다.
        replay_on일 때 chat()이 같은 태그의 다음 응답을 돌려준다 (프롬프트는 보지 않는다). 태그가 다르면 그 뒤로는 끈다."""
        self._replay = [r for r in (json.loads(l) for l in open(path, encoding="utf-8"))
                        if (r.get("response") or "").strip() and "replay_of" not in r]
        self.replay_stats = {"loaded": len(self._replay), "used": 0, "mismatch": 0}
        return len(self._replay)

    def chat(self, messages: list[dict], *, json_schema: dict | None = None, schema_name: str = "output",
             temperature: float | None = None, max_tokens: int | None = None, seed: int | None = None,
             tag: str = "") -> str:
        d = self.defaults
        body = {"model": self.model, "messages": messages,
                "temperature": d["temperature"] if temperature is None else temperature,
                "max_tokens": max_tokens or d["max_tokens"], "usage": {"include": True}}
        if self.provider:
            body["provider"] = self.provider
        if d.get("reasoning") is not None:
            body["reasoning"] = d["reasoning"]
        if seed is not None:
            body["seed"] = seed
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema_name, "strict": True, "schema": json_schema}}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "X-Title": "hypothesis-template-agent"}
        if self.replay_on and self._replay:            # v3 공통 초기화: 기준 실행의 응답을 순서대로 되돌려 준다
            rec = self._replay[0]
            if rec["tag"] == tag:
                self._replay.pop(0)
                self.replay_stats["used"] += 1
                if self.log_path:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "run_id": self.run_id,
                                             "tag": tag, "model": self.model, "replay_of": rec.get("run_id"),
                                             "seed": body.get("seed"), "messages": messages,
                                             "response": rec["response"]}, ensure_ascii=False) + "\n")
                return rec["response"]
            self.replay_stats["mismatch"] += 1          # 호출 순서가 갈라졌다: 이후로는 되돌려 주지 않는다
            self._replay = []
        last_err = None
        for attempt in range(d["retries"] + 1):
            t0 = time.time()
            try:
                r = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=body,
                                  timeout=d["timeout"])
                if r.status_code >= 500 or r.status_code == 429:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                if r.status_code != 200:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")   # 4xx는 재시도하지 않는다
                data = r.json()
                if "error" in data:
                    raise LLMError(f"응답 오류: {data['error']}")
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                self._record(messages, body, data, text, time.time() - t0, tag)
                if not text.strip():
                    # 사고 토큰만 쓰고 본문이 빈 응답 (finish_reason=length 등). 다시 요청한다.
                    # 2026-11-29: 같은 시드로는 같은 사고 루프가 되풀이되므로(Qwen) 재시도 때 시드를 바꾼다
                    if seed is not None:
                        body["seed"] = seed + 1000 * (attempt + 1)
                    raise LLMError(f"빈 응답 (finish_reason={choice.get('finish_reason')})")
                return text
            except (requests.RequestException, LLMError) as e:
                last_err = e
                if isinstance(e, LLMError) and str(e).startswith("HTTP 4") and "HTTP 429" not in str(e):
                    raise
                time.sleep(min(30, 2 ** attempt * 2))
        raise LLMError(f"재시도 후에도 실패: {last_err}")

    def _record(self, messages, body, data, text, seconds, tag) -> None:
        u = data.get("usage") or {}
        t = self.totals
        t["calls"] += 1
        t["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        t["completion_tokens"] += int(u.get("completion_tokens") or 0)
        t["cost"] += float(u.get("cost") or 0.0)
        t["seconds"] += seconds
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"at": datetime.now().isoformat(timespec="seconds"), "run_id": self.run_id, "tag": tag,
               "model": self.model, "served_model": data.get("model"), "provider": data.get("provider"),
               "temperature": body["temperature"], "seed": body.get("seed"),
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "cost": u.get("cost"), "seconds": round(seconds, 2),
               "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               "messages": messages, "response": text}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
