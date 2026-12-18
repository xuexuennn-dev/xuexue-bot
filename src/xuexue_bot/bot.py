"""Core ForecastBot implementation for xuexue-bot.

Built on Metaculus's official `forecasting-tools` SDK with:
- Zero-cost multi-source live research (Polymarket, Manifold, Kalshi, Google News RSS, resolution URLs)
- Optional AskNews / OpenRouter `:online` augmentation when credits are available
- Configurable multi-model ensemble roster (rotates across models to reduce correlated errors)
- Superforecaster outside-view + market-anchor prompting
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone

from forecasting_tools import (
    AskNewsSearcher,
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

from xuexue_bot.research import gather_free_research

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class XuexueForecastBot(ForecastBot):
    """Multi-source, multi-model superforecasting bot for Metaculus FutureEval."""

    _max_concurrent_questions = 1
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    def __init__(
        self,
        *args,
        forecast_models: list[str] | None = None,
        research_llm_model: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.forecast_models = forecast_models or []
        self.research_llm_model = (research_llm_model or "").strip()
        self._call_counter = 0

    def _next_forecaster_llm(self) -> GeneralLlm:
        """Rotate across configured models so ensemble calls capture model diversity."""
        if not self.forecast_models:
            return self.get_llm("default", "llm")
        model_name = self.forecast_models[self._call_counter % len(self.forecast_models)]
        self._call_counter += 1
        return GeneralLlm(
            model=model_name,
            temperature=0.3,
            timeout=90,
            allowed_tries=2,
        )

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            parts: list[str] = []

            free_brief = await gather_free_research(
                question_text=question.question_text,
                background_info=question.background_info or "",
                resolution_criteria=question.resolution_criteria or "",
                fine_print=question.fine_print or "",
                enable_markets=_env_bool("ENABLE_MARKET_RESEARCH", True),
                enable_news=_env_bool("ENABLE_NEWS_RESEARCH", True),
                enable_urls=_env_bool("ENABLE_URL_FETCH", True),
            )
            parts.append(free_brief)

            # Optional AskNews enrichment when credentials are present
            if os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"):
                try:
                    asknews_summary = await AskNewsSearcher().call_preconfigured_version(
                        "asknews/news-summaries", question.question_text
                    )
                    if asknews_summary:
                        parts.append(f"### AskNews Briefing\n{asknews_summary}")
                except Exception as exc:
                    logger.warning("AskNews call failed, continuing with free research: %s", exc)

            # Optional online-search LLM (e.g. openrouter/openai/gpt-5.2:online with donated credits)
            if self.research_llm_model:
                try:
                    researcher_llm = GeneralLlm(
                        model=self.research_llm_model,
                        temperature=0.1,
                        timeout=90,
                        allowed_tries=2,
                    )
                    r_prompt = clean_indents(
                        f"""
                        You are a factual research assistant for a superforecaster.
                        Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")} UTC.
                        Summarize the latest verified facts, base rates, official statistics, and recent developments relevant to this question.
                        Do NOT output a forecast probability yourself. Flag clearly if the event appears already resolved.

                        Question: {question.question_text}
                        Resolution criteria: {question.resolution_criteria}
                        Fine print: {question.fine_print}
                        """
                    )
                    llm_research = await researcher_llm.invoke(r_prompt)
                    if llm_research:
                        parts.append(f"### Online LLM Research ({self.research_llm_model})\n{llm_research}")
                except Exception as exc:
                    logger.warning("Online research LLM failed: %s", exc)

            combined = "\n\n".join(p for p in parts if p)
            logger.info("Gathered %d chars of research for %s", len(combined), question.page_url)
            return combined

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in Metaculus FutureEval.
            Today is {today} UTC.

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution Criteria (these have NOT yet been satisfied unless proven otherwise):
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            Research Briefing:
            {research}

            Follow this disciplined forecasting process concisely:
            1. **Horizon & Resolution Check**: How much time remains until resolution, and are there edge cases in the resolution criteria?
            2. **Outside View / Base Rate**: What is the historical base rate or status quo outcome?
            3. **Market & Expert Anchor**: If liquid prediction markets (Polymarket/Kalshi/Manifold) appear above, treat them as a strong starting anchor; only diverge sharply if you have specific new evidence not priced in.
            4. **Inside View Updates**: Briefly weigh the strongest evidence for Yes vs. No.
            5. **Calibration Check**: Avoid extreme overconfidence (near 0% or 100%) unless the outcome is virtually locked in.

            {self._get_conditional_disclaimer(question)}

            End with a final line in exact format:
            Probability: ZZ%
            """
        )
        forecaster = self._next_forecaster_llm()
        reasoning = await forecaster.invoke(prompt)
        parsed: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=(
                "Extract the final binary probability forecast. "
                "If the text says the question already resolved in the past, do not parse."
            ),
        )
        pred = max(0.01, min(0.99, parsed.prediction_in_decimal))
        tagged_reasoning = f"[Model: {forecaster.model}]\n{reasoning}"
        return ReasonedPrediction(prediction_value=pred, reasoning=tagged_reasoning)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in Metaculus FutureEval.
            Today is {today} UTC.

            Question:
            {question.question_text}

            Options: {question.options}

            Background:
            {question.background_info}

            Resolution Criteria:
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            Research Briefing:
            {research}

            Analyze concisely:
            1. Time left & resolution rules.
            2. Base rate & status quo option.
            3. Prediction market / expert anchors (if present).
            4. Key evidence separating the top options, while keeping non-trivial probability mass on plausible tail options.

            {self._get_conditional_disclaimer(question)}

            List final probabilities summing to 100% for every option in exact order {question.options}:
            Option_Name: XX%
            """
        )
        forecaster = self._next_forecaster_llm()
        reasoning = await forecaster.invoke(prompt)
        parsed: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=f"Option names MUST match exactly: {question.options}. Include all options.",
        )
        tagged_reasoning = f"[Model: {forecaster.model}]\n{reasoning}"
        return ReasonedPrediction(prediction_value=parsed, reasoning=tagged_reasoning)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        upper_msg, lower_msg = self._bound_messages(question)
        units = question.unit_of_measure or "Not stated (infer from criteria)"
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in Metaculus FutureEval.
            Today is {today} UTC.

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution Criteria:
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            Units: {units}
            {lower_msg}
            {upper_msg}

            Research Briefing:
            {research}

            Formatting rules:
            - Match the exact requested units ({units}).
            - Never use scientific notation.
            - Percentiles must strictly increase from Percentile 10 to Percentile 90.
            - Be humble: keep a reasonably wide 10th–90th interval to avoid severe log-score penalties.

            Analyze concisely: (a) horizon, (b) current/latest known value & status quo, (c) trend & market expectations, (d) low-tail and high-tail scenarios.
            {self._get_conditional_disclaimer(question)}

            End with exact lines:
            Percentile 10: XX
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX
            """
        )
        forecaster = self._next_forecaster_llm()
        reasoning = await forecaster.invoke(prompt)
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=(
                f"Parse a single strictly increasing numeric percentile distribution in units '{question.unit_of_measure}'. "
                f"No scientific notation. Bounds reference: [{question.lower_bound}, {question.upper_bound}]."
            ),
        )
        dist = NumericDistribution.from_question(percentile_list, question)
        tagged_reasoning = f"[Model: {forecaster.model}]\n{reasoning}"
        return ReasonedPrediction(prediction_value=dist, reasoning=tagged_reasoning)

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        upper_msg, lower_msg = self._bound_messages(question)
        prompt = clean_indents(
            f"""
            You are a calibrated superforecaster competing in Metaculus FutureEval.
            Today is {today} UTC.

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution Criteria:
            {question.resolution_criteria}

            Fine Print:
            {question.fine_print}

            {lower_msg}
            {upper_msg}

            Research Briefing:
            {research}

            Use YYYY-MM-DD dates in strictly increasing chronological order from Percentile 10 to Percentile 90.
            {self._get_conditional_disclaimer(question)}

            End with exact lines:
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            """
        )
        forecaster = self._next_forecaster_llm()
        reasoning = await forecaster.invoke(prompt)
        date_percentiles: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=(
                f"Parse a single strictly increasing chronological list of DatePercentile values between "
                f"{question.lower_bound} and {question.upper_bound}."
            ),
        )
        percentiles = [
            Percentile(percentile=p.percentile, value=p.value.timestamp())
            for p in date_percentiles
        ]
        dist = NumericDistribution.from_question(percentiles, question)
        tagged_reasoning = f"[Model: {forecaster.model}]\n{reasoning}"
        return ReasonedPrediction(prediction_value=dist, reasoning=tagged_reasoning)

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info = await self._make_prediction(question.parent, research)
        child_info = await self._make_prediction(question.child, research)
        yes_info = await self._make_prediction(question.question_yes, research)
        no_info = await self._make_prediction(question.question_no, research)
        full_reasoning = (
            f"## Parent\n{parent_info.reasoning}\n\n"
            f"## Child\n{child_info.reasoning}\n\n"
            f"## If Yes\n{yes_info.reasoning}\n\n"
            f"## If No\n{no_info.reasoning}"
        )
        pred = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore[arg-type]
            child=child_info.prediction_value,  # type: ignore[arg-type]
            prediction_yes=yes_info.prediction_value,  # type: ignore[arg-type]
            prediction_no=no_info.prediction_value,  # type: ignore[arg-type]
        )
        return ReasonedPrediction(prediction_value=pred, reasoning=full_reasoning)

    @staticmethod
    def _bound_messages(question: NumericQuestion | DateQuestion) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            hi = question.nominal_upper_bound if question.nominal_upper_bound is not None else question.upper_bound
            lo = question.nominal_lower_bound if question.nominal_lower_bound is not None else question.lower_bound
            unit = question.unit_of_measure or ""
        else:
            hi = question.upper_bound.date().isoformat()
            lo = question.lower_bound.date().isoformat()
            unit = ""

        upper_msg = (
            f"Upper bound is OPEN (values may exceed {hi} {unit})."
            if question.open_upper_bound
            else f"Upper bound is CLOSED (outcome cannot exceed {hi} {unit})."
        )
        lower_msg = (
            f"Lower bound is OPEN (values may fall below {lo} {unit})."
            if question.open_lower_bound
            else f"Lower bound is CLOSED (outcome cannot fall below {lo} {unit})."
        )
        return upper_msg, lower_msg

    @staticmethod
    def _get_conditional_disclaimer(question: MetaculusQuestion) -> str:
        if getattr(question, "conditional_type", None) not in {"yes", "no"}:
            return ""
        return (
            "This is a conditional sub-question: forecast ONLY the child question assuming "
            "the parent condition holds."
        )
