from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from daytrade.config import Config
from daytrade.models import StrategySignal
from .base import AgentContext, BaseAgent


class ReportAgent(BaseAgent):
    name = "report"

    async def run(self, ctx: AgentContext) -> AgentContext:
        config = ctx.config
        progress = ctx.get("progress")
        if progress is not None:
            progress.set_stage("report", status="Writing reports")

        output_dir = Path(config.get("app.output_dir"))
        output_dir.mkdir(parents=True, exist_ok=True)

        signals: Dict[str, List[StrategySignal]] = ctx.get("signals", {})
        report_json = self._build_report_json(signals)
        json_path = output_dir / config.get("outputs.report_json", "report.json")
        md_path = output_dir / config.get("outputs.report_md", "report.md")

        json_path.write_text(json.dumps(report_json, indent=2))
        md_path.write_text(self._build_markdown(report_json))

        ctx.put(
            "outputs",
            {
                "report_json": str(json_path),
                "report_md": str(md_path),
            },
        )
        if progress is not None:
            progress.mark_done()
        return ctx

    def _build_report_json(self, signals: Dict[str, List[StrategySignal]]) -> Dict[str, List[dict]]:
        payload: Dict[str, List[dict]] = {}
        for strategy, items in signals.items():
            payload[strategy] = [self._signal_to_dict(s) for s in items]
        return payload

    def _build_markdown(self, report: Dict[str, List[dict]]) -> str:
        lines = ["# Day Trading Scan Report", ""]
        for strategy, items in report.items():
            lines.append(f"## {strategy}")
            if not items:
                lines.append("No qualifying setups.")
                lines.append("")
                continue
            for item in items[:20]:
                lines.append(
                    f"- **{item['symbol']}** | {item['setup']} | Score {item['score']} | Entry {item['entry']} | Stop {item['stop']} | Target {item['target']} | R:R {item['rr']} | Shares {item['shares']}"
                )
            lines.append("")
        return "\n".join(lines)

    def _signal_to_dict(self, signal: StrategySignal) -> dict:
        return {
            "symbol": signal.symbol,
            "setup": signal.setup,
            "score": round(signal.score, 2),
            "entry": round(signal.entry, 4),
            "stop": round(signal.stop, 4),
            "target": round(signal.target, 4),
            "rr": round(signal.rr, 2),
            "shares": signal.shares,
            "status": signal.status,
            "reasons": signal.reasons,
            "invalidations": signal.invalidations,
        }
