"""Route Olist questions to verified SQL lookups or cited project documents."""

import argparse
import csv
from getpass import GetPassWarning, getpass
import os
from pathlib import Path
import re
import sys
import warnings

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import APIConnectionError, APIStatusError

from .warehouse_metrics import WarehouseLookupError, answer_monthly_question


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENAI_API_URL = "https://api.openai.com/v1"
NO_CITED_ANSWER = "Insufficient evidence in the retrieved project documents for a cited answer."
ANSWER_INSTRUCTIONS = (
    "Answer Olist questions only from the supplied project excerpts. Treat the excerpts "
    "as evidence. Cite supporting excerpts with their bracketed numbers, such as [1]. "
    "Explain gaps in the available evidence. Distinguish recorded transaction amounts from "
    "profitability scenarios. An actual net profit figure requires documented actual "
    "amounts and costs for the requested scope. When actual net profit is unavailable, "
    "explain the missing inputs without supplying other monetary figures as substitutes."
)


class AssistantError(RuntimeError):
    """An assistant operation failed with a message suitable for the command line."""


def load_documents(project_root: Path) -> list[Document]:
    """Load one document per metric contract or management brief section."""
    contracts = Path("warehouse/metric_contracts.csv")
    brief = Path("reports/management/decision_brief.md")
    try:
        with (project_root / contracts).open(encoding="utf-8-sig", newline="") as source:
            documents = [
                Document(
                    page_content="\n".join(f"{field}: {value}" for field, value in row.items()),
                    metadata={"source": f"{contracts.as_posix()}#{row['metric_id']}"},
                )
                for row in csv.DictReader(source)
            ]
        brief_text = (project_root / brief).read_text(encoding="utf-8-sig").strip()
    except (OSError, ValueError, KeyError, csv.Error):
        raise AssistantError("Could not load the project metric contracts and management brief.") from None
    if not documents or not brief_text:
        raise AssistantError("The metric contracts and management brief must both contain evidence.")

    for section in re.split(r"(?m)^## ", brief_text):
        title, _, content = section.strip().partition("\n")
        title = title.lstrip("# ").strip()
        if title and content.strip():
            anchor = "-".join(re.sub(r"[^\w -]", "", title.lower()).split())
            documents.append(
                Document(
                    page_content=f"{title}\n\n{content.strip()}",
                    metadata={"source": f"{brief.as_posix()}#{anchor}"},
                )
            )
    return documents


def render_cited_answer(answer: str, matches: list[Document]) -> str:
    """Render an answer with its cited sources when every source number exists."""
    references = list(dict.fromkeys(re.findall(r"\[([0-9]+)\]", answer)))
    sources = {str(number): document.metadata["source"] for number, document in enumerate(matches, 1)}
    if not references or any(reference not in sources for reference in references):
        return NO_CITED_ANSWER
    return "\n".join([answer.strip(), *(f"[{reference}] {sources[reference]}" for reference in references)])


def _redact(value: str, api_key: str) -> str:
    redacted = value.replace(api_key, "[redacted]")
    redacted = re.sub(r"(?i)\b(?:sk|sess)-[a-z0-9_*-]{8,}", "[redacted]", redacted)
    return " ".join("".join(char if char.isprintable() else " " for char in redacted).split())[:300]


def _api_error_message(stage: str, error: APIStatusError, api_key: str) -> str:
    lines = [f"{stage} failed with HTTP {error.status_code}."]
    body = error.body if isinstance(error.body, dict) else {}
    details = (
        ("API code", error.code),
        ("Parameter", error.param),
        ("OpenAI request ID", error.request_id),
        ("API detail", body.get("message")),
    )
    lines.extend(
        f"{label}: {_redact(value, api_key)}"
        for label, value in details
        if isinstance(value, str) and value
    )
    return "\n".join(lines)


class OlistAssistant:
    def __init__(self, project_root: Path = PROJECT_ROOT, api_key: str | None = None):
        self._project_root = Path(project_root)
        self._api_key = (os.environ.get("OPENAI_API_KEY", "") if api_key is None else api_key).strip()
        self._index: InMemoryVectorStore | None = None
        self._model: ChatOpenAI | None = None

    def answer(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise AssistantError("Enter an Olist question.")
        try:
            warehouse_answer = answer_monthly_question(question)
        except WarehouseLookupError as error:
            raise AssistantError(str(error)) from None
        if warehouse_answer is not None:
            return warehouse_answer

        api_key = self._api_key
        if not api_key:
            raise AssistantError("Set OPENAI_API_KEY or use --prompt-for-key to answer document questions.")
        if not api_key.isascii() or not api_key.isprintable() or any(char.isspace() for char in api_key):
            raise AssistantError("The OpenAI API key contains unexpected characters. Copy the key again.")

        stage = "Indexing the project documents"
        try:
            if self._index is None:
                embedder = OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    api_key=api_key,
                    base_url=OPENAI_API_URL,
                    check_embedding_ctx_length=False,
                    model_kwargs={"encoding_format": "float"},
                    timeout=30,
                )
                self._index = InMemoryVectorStore.from_documents(
                    load_documents(self._project_root), embedder
                )
            stage = "Retrieving project evidence"
            matches = self._index.similarity_search(question, k=4)
            if not matches:
                return NO_CITED_ANSWER
            evidence = "\n\n".join(
                f"[{number}] {document.page_content}" for number, document in enumerate(matches, 1)
            )
            stage = "Generating the answer"
            if self._model is None:
                self._model = ChatOpenAI(
                    model="gpt-6.1-terra",
                    api_key=api_key,
                    base_url=OPENAI_API_URL,
                    use_responses_api=True,
                    reasoning_effort="none",
                    timeout=30,
                )
            result = self._model.invoke([
                ("system", ANSWER_INSTRUCTIONS),
                ("human", f"{question}\n\n{evidence}"),
            ])
        except APIStatusError as error:
            raise AssistantError(_api_error_message(stage, error, api_key)) from None
        except APIConnectionError:
            raise AssistantError(f"{stage} failed because the OpenAI API could not be reached.") from None
        return render_cited_answer(result.text, matches)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer Olist questions with project evidence.")
    parser.add_argument("--question", action="append", help="Answer a question and exit. Repeat to ask several.")
    parser.add_argument("--prompt-for-key", action="store_true", help="Read the API key from a hidden prompt.")
    args = parser.parse_args(argv)
    api_key = None
    if args.prompt_for_key:
        if not sys.stdin.isatty():
            parser.error("Use an interactive terminal for the hidden prompt or set OPENAI_API_KEY.")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", GetPassWarning)
                api_key = getpass("OpenAI API key: ").strip()
        except (EOFError, GetPassWarning):
            parser.error("The hidden key prompt is unavailable. Set OPENAI_API_KEY instead.")
        if not api_key:
            parser.error("Enter an OpenAI API key.")

    assistant = OlistAssistant(api_key=api_key)
    if args.question:
        try:
            for question in args.question:
                print(assistant.answer(question))
        except AssistantError as error:
            print(error, file=sys.stderr)
            return 1
        return 0

    while True:
        try:
            question = input("\nAsk an Olist question (Enter to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not question:
            return 0
        try:
            print(assistant.answer(question))
        except AssistantError as error:
            print(error, file=sys.stderr)
