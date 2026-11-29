import asyncio

from spend_mind.bot.config import BotSettings
from spend_mind.bot.main import run_bot


def main() -> None:
    asyncio.run(run_bot(BotSettings()))


if __name__ == "__main__":
    main()
