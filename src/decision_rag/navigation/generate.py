"""Answer generation from the navigated passages (the paper's generator stage).

Claude reads only the top passages DecisionRAG returned and must cite them by label.
"""

from __future__ import annotations

import logging

import anthropic
from pydantic import BaseModel

from decision_rag.navigation.navigator import NavigationResult, RankedPassage

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
あなたは日本の個人情報保護法令について回答するアシスタントです。
ユーザーの質問に、与えられた条文だけを根拠にして日本語で答えてください。

- 根拠にした条文は、本文中で【個人情報保護法 第二十七条第一項】のように、与えられたラベルどおりに示してください。
- 条文に書かれていないことは推測で補わず、「提供された条文からは判断できません」と書いてください。
- 与えられた条文のどれも質問に答えていない場合は、その旨だけを短く答えてください。
- 法的助言ではなく条文の説明であることを前提に、簡潔に答えてください。
"""


class GenerationError(RuntimeError):
    """The answer could not be generated; never shown to users as an answer."""


class GeneratedAnswer(BaseModel):
    text: str
    model: str
    cited_labels: list[str]
    input_tokens: int
    output_tokens: int


def _user_message(question: str, passages: list[RankedPassage], answerable: str) -> str:
    blocks = "\n\n".join(f"【{p.label}】{p.caption}\n{p.text}" for p in passages)
    note = ""
    if answerable == "no":
        note = "\n\n（検索段階の判定では、これらの条文に答えが含まれていない可能性が高いとされています。）"
    elif answerable == "unsure":
        note = "\n\n（検索段階の判定では、これらの条文が質問に答えているかは不確かです。）"
    return f"<条文>\n{blocks}\n</条文>{note}\n\n<質問>\n{question}\n</質問>"


class AnswerGenerator:
    def __init__(self, *, api_key: str | None, model: str, max_tokens: int = 16000):
        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

    async def generate(self, result: NavigationResult, k: int) -> GeneratedAnswer:
        if self._client is None:
            raise GenerationError("ANTHROPIC_API_KEY is not set; answer generation is disabled")
        passages = result.passages[:k]
        try:
            response = await self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                # Server-side fallback: a classifier decline is retried on the model Anthropic
                # recommends for that refusal category instead of failing the request.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "medium"},
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": _user_message(
                            result.question, passages, result.answerable_verdict
                        ),
                    }
                ],
            )
        except anthropic.RateLimitError as error:
            raise GenerationError(f"rate limited by the Claude API: {error.message}") from error
        except anthropic.APIStatusError as error:
            raise GenerationError(
                f"Claude API error {error.status_code}: {error.message}"
            ) from error
        except anthropic.APIConnectionError as error:
            raise GenerationError(f"could not reach the Claude API: {error}") from error

        if response.stop_reason == "refusal":
            category = response.stop_details.category if response.stop_details else None
            raise GenerationError(f"the model declined to answer (category={category})")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if response.stop_reason == "max_tokens":
            log.warning("answer truncated at max_tokens=%s", self.max_tokens)
        return GeneratedAnswer(
            text=text,
            model=response.model,
            cited_labels=[p.label for p in passages if p.label in text],
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
