def get_simulation_logger():
    import logging

    if "simulation_logger" in logging.Logger.manager.loggerDict:
        logger = logging.getLogger("simulation_logger")
    else:
        logger = logging.getLogger("simulation_logger")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        hander = logging.StreamHandler()
        hander = logging.FileHandler("dynamic_simulator.log")
        hander.setLevel(logging.INFO)
        hander.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(hander)
    return logger

import logging
import os

class LoggerManager:
    def __init__(self, name: str = "solver", console: bool = True):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False  # 防止重复输出

        self.console_enabled = console
        self.console_handler = None
        self.file_handler = None

        if self.console_enabled:
            self._add_console_handler()

    def _add_console_handler(self):
        if not self.console_handler:
            self.console_handler = logging.StreamHandler()
            formatter = logging.Formatter("%(message)s")
            self.console_handler.setFormatter(formatter)
            self.logger.addHandler(self.console_handler)

    def _remove_file_handler(self):
        for handler in self.logger.handlers:
            if isinstance(handler, logging.FileHandler):
                self.logger.removeHandler(handler)
                handler.close()

    def switch_to_file(self, log_dir: str, file_name: str=None):
        self._remove_file_handler()
        os.makedirs(log_dir, exist_ok=True)
        file_name = file_name if file_name else f"{self.logger.name}.log"
        self.file_handler = logging.FileHandler(os.path.join(log_dir, file_name), mode='a', encoding='utf-8')
        formatter = logging.Formatter("%(message)s")
        self.file_handler.setFormatter(formatter)
        self.logger.addHandler(self.file_handler)

    def log(self) -> logging.Logger:
        return self.logger

    def close(self):
        self._remove_file_handler()
        if self.console_handler:
            self.logger.removeHandler(self.console_handler)
            self.console_handler.close()
            self.console_handler = None

    def debug(self, msg: str, *args, **kwargs):
        self.logger.debug(msg, *args, **kwargs)
    def info(self, msg: str, *args, **kwargs):
        self.logger.info(msg, *args, **kwargs)