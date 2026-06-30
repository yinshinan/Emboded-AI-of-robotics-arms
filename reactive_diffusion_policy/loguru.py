"""Small local fallback for the external ``loguru`` package.

This repository uses only a narrow subset of Loguru's API. The real package is
still preferred when it is installed outside this source tree, but this module
keeps robot bringup usable on offline machines where ``pip install loguru`` is
blocked by network/proxy issues.
"""

from __future__ import annotations

import contextlib
import functools
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional


class _FallbackLogger:
    def __init__(self):
        self._logger = logging.getLogger("reactive_diffusion_policy")
        self._logger.setLevel(logging.DEBUG)
        self._handler_id = 0
        self._handlers: Dict[int, logging.Handler] = {}

        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            self._logger.addHandler(handler)

    @staticmethod
    def _format_message(message: Any, *args: Any, **kwargs: Any) -> str:
        text = str(message)
        if not args and not kwargs:
            return text

        if "{" in text:
            try:
                return text.format(*args, **kwargs)
            except Exception:
                pass

        if args:
            try:
                return text % args
            except Exception:
                pass

        return " ".join([text, *(str(arg) for arg in args)])

    def _log(self, level: int, message: Any, *args: Any, exc_info: bool = False, **kwargs: Any):
        self._logger.log(level, self._format_message(message, *args, **kwargs), exc_info=exc_info)

    def trace(self, message: Any, *args: Any, **kwargs: Any):
        self.debug(message, *args, **kwargs)

    def debug(self, message: Any, *args: Any, **kwargs: Any):
        self._log(logging.DEBUG, message, *args, **kwargs)

    def info(self, message: Any, *args: Any, **kwargs: Any):
        self._log(logging.INFO, message, *args, **kwargs)

    def success(self, message: Any, *args: Any, **kwargs: Any):
        self._log(logging.INFO, message, *args, **kwargs)

    def warning(self, message: Any, *args: Any, **kwargs: Any):
        self._log(logging.WARNING, message, *args, **kwargs)

    def error(self, message: Any, *args: Any, **kwargs: Any):
        self._log(logging.ERROR, message, *args, **kwargs)

    def critical(self, message: Any, *args: Any, **kwargs: Any):
        self._log(logging.CRITICAL, message, *args, **kwargs)

    def exception(self, message: Any, *args: Any, **kwargs: Any):
        self._log(logging.ERROR, message, *args, exc_info=True, **kwargs)

    def add(self, sink: Any, *args: Any, level: str = "DEBUG", format: Optional[str] = None, **kwargs: Any) -> int:
        self._handler_id += 1
        handler_id = self._handler_id

        if hasattr(sink, "write"):
            handler = logging.StreamHandler(sink)
        else:
            Path(str(sink)).parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(str(sink))

        handler.setLevel(getattr(logging, str(level).upper(), logging.DEBUG))
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        self._logger.addHandler(handler)
        self._handlers[handler_id] = handler
        return handler_id

    def remove(self, handler_id: Optional[int] = None):
        if handler_id is None:
            handler_ids = list(self._handlers)
        else:
            handler_ids = [handler_id]

        for current_id in handler_ids:
            handler = self._handlers.pop(current_id, None)
            if handler is None:
                continue
            self._logger.removeHandler(handler)
            handler.close()

    def bind(self, **kwargs: Any) -> "_FallbackLogger":
        return self

    def opt(self, *args: Any, **kwargs: Any) -> "_FallbackLogger":
        return self

    def level(self, *args: Any, **kwargs: Any):
        return None

    def configure(self, *args: Any, **kwargs: Any):
        return None

    def disable(self, *args: Any, **kwargs: Any):
        return None

    def enable(self, *args: Any, **kwargs: Any):
        return None

    def catch(self, func: Optional[Callable[..., Any]] = None, *args: Any, **kwargs: Any):
        def decorator(inner: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(inner)
            def wrapper(*inner_args: Any, **inner_kwargs: Any):
                try:
                    return inner(*inner_args, **inner_kwargs)
                except Exception as exc:
                    self.exception(exc)
                    raise

            return wrapper

        if func is None:
            return decorator
        return decorator(func)

    @contextlib.contextmanager
    def contextualize(self, **kwargs: Any) -> Iterator[None]:
        yield


logger = _FallbackLogger()
