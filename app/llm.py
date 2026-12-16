import logging

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APIStatusError,
)

from openai.types.chat import ChatCompletionMessageParam

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from app.config import settings


logger = logging.getLogger(__name__)


def is_retryable_error(exc: BaseException) -> bool:

    if isinstance(exc, APIConnectionError):
        return True

    if isinstance(exc, APIStatusError):
        return exc.status_code in {
            429, 500, 502, 503, 504
        }

    return False


class LLMService:

    def __init__(
        self,
        client: AsyncOpenAI,
    ) -> None:

        self.client = client
        self.model = settings.llm_default_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    @retry(
        retry=retry_if_exception(is_retryable_error),
        stop=stop_after_attempt(5),
        wait=wait_exponential(
            multiplier=2,
            min=2,
            max=30,
        ),
        before_sleep=before_sleep_log(
            logger,
            logging.WARNING,
        ),
        reraise=True,
    )
    async def generate(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> str:

        if not messages:
            raise ValueError("Messages cannot be empty.")

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        if not response.choices:
            raise ValueError("No completion choices returned.")

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise ValueError("Empty response from LLM.")

        return content.strip()
