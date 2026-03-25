import logging


if __name__ == "__main__":
    if __debug__:
        print("Debug mode is on")
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    fh = logging.FileHandler("test.log")
    logger.addHandler(ch)
    logger.addHandler(fh)

    logger.info("This is a test message")
    pass