import asyncio
import logging
from time import perf_counter

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from app.config import settings
from app.llm import LLMService


async def main() -> None:

    async with AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        max_retries=0,
        timeout=60.0,
    ) as client:

        service = LLMService(client=client)

        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": (
                    "You are an AWS technical assistant. "
                    "Answer concisely in Brazilian Portuguese."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Quais são os principais benefícios "
                    "do Amazon S3?"
                ),
            },
        ]

        start = perf_counter()

        answer = await service.generate(
            messages=messages
        )

        elapsed = (perf_counter() - start) * 1000

        print(f"Model endpoint: {service.model}")
        print(f"Generation time: {elapsed:.2f} ms")
        print("\nAnswer:\n")
        print(answer)


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    asyncio.run(main())
