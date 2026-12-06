
import logging

from config import LOG_LEVEL


def get_logger(name: str):

    # Configure root logging only once
    if not logging.getLogger().handlers:

        logging.basicConfig(
            level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
            format=(
                "%(asctime)s | "
                "%(levelname)s | "
                "%(name)s | "
                "%(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S"
        )

    return logging.getLogger(name)
