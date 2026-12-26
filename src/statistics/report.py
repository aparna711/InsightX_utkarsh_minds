"""Executive report generator combining KPIs, descriptive stats, hypothesis tests, and cleaning logs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from src.data.cleaning_log import CleaningLog

if TYPE_CHECKING:
    from src.genai.analyst import VerifiedAnalyticsBrief


class ReportGenerator:
    """Formats verified analytics briefs and cleaning audits into Markdown or JSON reports."""

    def __init__(self, platform_name: str = "InsightX") -> None:
        self.platform_name = platform_name

    def generate_markdown(
        self,
        brief: VerifiedAnalyticsBrief,
        cleaning_log: CleaningLog | None = None,
        ai_narrative: str | None = None,
    ) -> str:
        """Render a self-contained Markdown analytics report using verified metrics only."""
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        kpis = brief.kpis
        lines: list[str] = [
            f"# {self.platform_name} Verified Business Analytics Report",
            f"_Generated: {generated_at}_",
            "",
            "## 1. Key Performance Indicators",
            f"- **Total Revenue:** ₹{kpis.get('total_revenue_inr', 0):,.2f}",
            f"- **Total Orders:** {kpis.get('total_orders', 0):,}",
            f"- **Average Order Value:** ₹{kpis.get('average_order_value_inr', 0):,.2f}",
        ]
        if kpis.get("unique_customers") is not None:
            lines.append(f"- **Unique Customers:** {kpis['unique_customers']:,}")
        if kpis.get("estimated_profit_inr") is not None:
            lines.append(f"- **Estimated Profit:** ₹{kpis['estimated_profit_inr']:,.2f}")

        if brief.latest_month_comparison:
            lm = brief.latest_month_comparison
            lines.extend(
                [
                    "",
                    "## 2. Latest Month Performance",
                    f"- **Latest Month:** {lm.get('latest_month')}",
                    f"- **Latest Month Revenue:** ₹{float(lm.get('latest_month_revenue_inr') or 0):,.2f}",
                    f"- **Previous Month Revenue:** ₹{float(lm.get('prev_month_revenue_inr') or 0):,.2f}"
                    if lm.get("prev_month_revenue_inr") is not None
                    else "- **Previous Month Revenue:** N/A",
                    f"- **MoM Change (%):** {lm.get('mom_growth_pct')}%"
                    if lm.get("mom_growth_pct") is not None
                    else "- **MoM Change (%):** N/A",
                ]
            )

        if brief.hypothesis_tests:
            lines.extend(["", "## 3. Hypothesis Testing Summary"])
            for test in brief.hypothesis_tests:
                lines.append(
                    f"- **{test['test_key']}** ({test['test']}): "
                    f"stat={test['statistic']}, p={test['p_value']}, "
                    f"{test['effect_size_name']}={test['effect_size']} -> {test['decision']}"
                )

        if cleaning_log is not None:
            summary = cleaning_log.summary()
            lines.extend(
                [
                    "",
                    "## 4. Data Quality Audit Summary",
                    f"- **Total Cleaning Decisions:** {summary['total_decisions']}",
                    f"- **Total Rows Affected:** {summary['total_rows_affected']}",
                ]
            )

        if ai_narrative:
            lines.extend(["", "## 5. AI Analyst Explanation", ai_narrative])

        return "\n".join(lines)

    def generate_json(
        self,
        brief: VerifiedAnalyticsBrief,
        cleaning_log: CleaningLog | None = None,
    ) -> str:
        """Render a structured JSON payload of verified results."""
        payload: dict[str, Any] = {
            "platform": self.platform_name,
            "verified_brief": brief.to_dict(),
        }
        if cleaning_log is not None:
            payload["cleaning_summary"] = cleaning_log.summary()
        return json.dumps(payload, indent=2, default=str)
