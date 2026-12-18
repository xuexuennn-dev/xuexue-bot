"""CLI entrypoint for xuexue-bot."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from dotenv import load_dotenv
from forecasting_tools import GeneralLlm, MetaculusClient

# Allow running directly without editable install
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from xuexue_bot.bot import XuexueForecastBot  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("xuexue-bot")


def parse_models() -> tuple[list[str], str, str]:
    raw = os.getenv("FORECAST_MODELS", "deepseek/deepseek-chat")
    models = [m.strip() for m in raw.split(",") if m.strip()]
    parser_model = os.getenv("PARSER_MODEL", models[0]).strip()
    research_llm = os.getenv("RESEARCH_LLM_MODEL", "").strip()
    return models, parser_model, research_llm


def build_bot(publish: bool, skip_previously_forecasted: bool) -> XuexueForecastBot:
    models, parser_model, research_llm = parse_models()
    per_model = int(os.getenv("PREDICTIONS_PER_MODEL", "2"))
    total_preds = max(1, len(models) * per_model)

    logger.info(
        "Initializing xuexue-bot | publish=%s | models=%s | total_preds_per_q=%d | parser=%s",
        publish,
        models,
        total_preds,
        parser_model,
    )

    return XuexueForecastBot(
        research_reports_per_question=1,
        predictions_per_research_report=total_preds,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to="reports",
        skip_previously_forecasted_questions=skip_previously_forecasted,
        extra_metadata_in_explanation=True,
        forecast_models=models,
        research_llm_model=research_llm,
        llms={
            "default": GeneralLlm(model=models[0], temperature=0.3, timeout=90, allowed_tries=2),
            "parser": GeneralLlm(model=parser_model, temperature=0.0, timeout=60, allowed_tries=2),
            "summarizer": GeneralLlm(model=parser_model, temperature=0.0, timeout=60, allowed_tries=2),
            "researcher": "no_research",
        },
    )


async def run(args: argparse.Namespace) -> None:
    load_dotenv()
    if not os.getenv("METACULUS_TOKEN"):
        raise SystemExit("ERROR: METACULUS_TOKEN is not set in environment or .env")

    client = MetaculusClient()
    publish = not args.dry_run
    skip_done = args.mode != "test_questions"
    bot = build_bot(publish=publish, skip_previously_forecasted=skip_done)

    max_q = args.max_questions or int(os.getenv("MAX_QUESTIONS_PER_RUN", "15"))

    if args.only_posts:
        questions = [client.get_question_by_post_id(pid) for pid in args.only_posts]
        reports = await bot.forecast_questions(questions, return_exceptions=True)
    elif args.mode == "test_questions":
        questions = client.get_all_open_questions_from_tournament("bot-testing-area")
        questions = questions[:max_q]
        reports = await bot.forecast_questions(questions, return_exceptions=True)
    elif args.mode == "minibench":
        questions = client.get_all_open_questions_from_tournament(client.CURRENT_MINIBENCH_ID)
        questions = questions[:max_q]
        reports = await bot.forecast_questions(questions, return_exceptions=True)
    elif args.mode == "tournament":
        reports = []
        for tid in (client.CURRENT_AI_COMPETITION_ID, client.CURRENT_MINIBENCH_ID):
            try:
                qs = client.get_all_open_questions_from_tournament(tid)
                if qs:
                    logger.info("Tournament %s has %d open questions", tid, len(qs))
                    reports.extend(await bot.forecast_questions(qs[:max_q], return_exceptions=True))
                else:
                    logger.info("Tournament %s currently has 0 open questions", tid)
            except Exception as exc:
                logger.warning("Skipping tournament %s due to error: %s", tid, exc)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    bot.log_report_summary(reports)
    logger.info("Completed run with %d report entries.", len(reports))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run xuexue-bot on Metaculus FutureEval")
    parser.add_argument(
        "--mode",
        choices=["tournament", "minibench", "test_questions"],
        default="tournament",
        help="Target tournament set (default: tournament = seasonal + minibench)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate research and forecasts locally without publishing to Metaculus",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=0,
        help="Cap number of questions processed per run (0 uses MAX_QUESTIONS_PER_RUN)",
    )
    parser.add_argument(
        "--only-posts",
        type=int,
        nargs="+",
        help="Forecast specific Metaculus post IDs",
    )
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
