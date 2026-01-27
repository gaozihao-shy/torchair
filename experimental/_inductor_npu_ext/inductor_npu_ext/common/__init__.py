def _setup_logger(name):
    import logging
    import sys
    import os

    rank = os.getenv("RANK", "0")
    level = logging.DEBUG if os.getenv('TORCH_COMPILE_DEBUG', '0') == '1' else logging.ERROR

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        format_str = f'[%(asctime)s] [RANK{rank}] [%(levelname)s] %(message)s'
        formatter = logging.Formatter(
            format_str,
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)

        logger.addHandler(handler)
        logger.propagate = False

    return logger


logger = _setup_logger("inductor_asc")
