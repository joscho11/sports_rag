"""A guard that lets the model cache answer prompts and nothing else."""

from src import llm


class CacheMiss(RuntimeError):
    """A prompt had no saved answer and the guard does not allow a fresh call."""


class CacheOnly:
    """Context manager: inside it, llm.complete_cached can only return stored answers.

    allow_fresh=True lets misses through to the real model and counts the calls and tokens instead.
    complete is swapped out and the HTTP helper blocked, so a miss cannot reach the network by any route.
    """

    def __init__(self, allow_fresh=False):
        self.allow_fresh = allow_fresh
        self.misses = 0
        self.fresh_calls = 0
        self.fresh_tokens = 0

    def __enter__(self):
        self._complete, self._post = llm.complete, llm._timed_post
        llm.complete = self._complete_guarded
        if not self.allow_fresh:
            llm._timed_post = self._refuse
        return self

    def __exit__(self, *exc):
        llm.complete, llm._timed_post = self._complete, self._post
        return False

    def _refuse(self, *args, **kwargs):
        raise CacheMiss("network calls are blocked in cache-only mode")

    def _complete_guarded(self, prompt, provider, model=None, json_mode=False):
        if not self.allow_fresh:
            self.misses += 1
            raise CacheMiss(f"no saved answer for this prompt ({provider}, {model or 'default model'})")
        result = self._complete(prompt, provider, model, json_mode)
        self.fresh_calls += 1
        self.fresh_tokens += (result["input_tokens"] or 0) + (result["output_tokens"] or 0)
        return result
