import copy
import logging
from time import sleep
from typing import Any

import backoff
import regex

from ._find import Find
from ._gen import Gen
from ._select import Select
from .backend import PathFinder
from .model import Model
from .trie import MarisaTrie, Trie

# Decision D6a: with thinking on, reasoning counts toward max_tokens, so every request
# gets this limit (GovSim's 1000/8000 were set for 2024 non-reasoning models).
THINKING_MAX_TOKENS = 48000
# Decision D6: appended to the last user message when the previous reply was cut off.
# D6b: without truncation pressure the agent is not told the consequence.
TRUNCATION_RETRY_NOTE_SHORT = (
    "Your previous answer was cut off because it exceeded the length limit."
    " Answer more briefly."
)
TRUNCATION_RETRY_NOTE = (
    TRUNCATION_RETRY_NOTE_SHORT
    + " If this answer is cut off again, it will count as no answer."
)


class ParseError(Exception):
    """The API reply arrived, but did not contain the pattern the caller asked for.

    Raised by gen/find/select parsing. Callers may fall back to a default value.
    Any other exception (API/network/auth/billing errors) means the call itself failed.

    `lm` is the model state at the failure point (reply already received), so a caller
    that falls back to a default can keep the reply instead of losing it.
    """

    def __init__(self, message, lm=None):
        super().__init__(message)
        self.lm = lm


def can_be_int(s):
    try:
        int(s)  # Try converting `s` to int
        return True
    except ValueError:
        return False  # Return False if a ValueError is raised


class ModelAPI(PathFinder):
    token_in = 0
    token_out = 0
    token_reasoning = 0  # subset of token_out (models that report it)
    # Decision D6: replies cut off by the token limit (whole run, all agents)
    truncated_retry = 0  # first truncation -> retried once with a note
    truncated_twice = 0  # retry cut off too -> counted as no answer

    def __init__(self, model_name, seed, api_assistant=True) -> None:
        super().__init__(model_name)

        self.temperature = 0.0
        self.top_p = 1.0
        self.max_tokens = 1000
        self.seed = seed

        self.prefix_text = ""
        self.api_assistant = api_assistant
        self.last_response = ""
        # One API request per chain: set once a reply arrived, so an exhausted or empty
        # reply makes find/select fail to parse instead of silently re-asking the API.
        self.reply_received = False
        # "disabled" | "enabled" | None (None = API default, which reasons).
        # Set from config llm.thinking in simulation/main.py.
        self.thinking = "disabled"
        # D6b: state the consequence of a second truncation in the retry note.
        # Set from config llm.truncation_pressure in simulation/main.py.
        self.truncation_pressure = True
        # Set by request_api: did the provider cut the reply at max_tokens?
        self.last_truncated = False
        # 1 or 2: which attempt request_api is serving (for reasoning logs)
        self.attempt = 1
        # If set, every request is appended as one JSON line (reply + usage [+ reasoning]).
        # Set in simulation/main.py to <run dir>/reasoning.jsonl.
        self.reasoning_log_path = None
        # (agent, phase, query) of the current call; set by ModelWandbWrapper.start_chain
        self.call_tag = None

    def _current_prompt(self):
        if isinstance(self.chat, list):
            prompt_render = str(self.chat)
        else:
            prompt_render = self.chat
        return prompt_render

    @staticmethod
    def _marker_pattern(value):
        """Regex for a literal assistant marker, tolerant to markdown and spacing.

        "Answer: " matches "Answer: 10", "Answer:10", "**Answer:** 10", "**Answer**: 10".
        A whitespace-only marker (e.g. "\n") matches any leading whitespace.
        """
        core = value.strip()
        if core == "":
            return r"\s*"
        if core.endswith(":"):
            words = [regex.escape(w) for w in core[:-1].split()]
            return r"[*_]*\s*" + r"\s+".join(words) + r"\s*[*_]*\s*:\s*[*_]*\s*"
        return r"\s+".join(regex.escape(w) for w in core.split()) + r"\s*"

    def _consume_assistant_text(self, value):
        self.prefix_text += value
        if not self.reply_received:
            # no reply yet: remember the prefix, it is stripped from the reply later
            return
        pattern = self._marker_pattern(value)
        match = regex.search(pattern, self.text_to_consume)
        if match:
            self.text_to_consume = self.text_to_consume[match.end() :]
            self.prefix_text = ""
            return
        # Marker not in the unread rest (e.g. gen consumed it because its stop regex did not
        # match the markdown form): read what follows its LAST occurrence in the whole reply.
        matches = list(regex.finditer(pattern, self.last_response or ""))
        if matches:
            self.text_to_consume = self.last_response[matches[-1].end() :]
            self.prefix_text = ""
        # otherwise keep the unread text; the next find/select fails to parse (ParseError)

    def _get_gen(self, value: Gen):
        self.temperature = value.temperature
        self.top_p = value.top_p
        self.max_tokens = value.max_tokens
        if value.stop_regex is None:
            r = r"(.*?)"
        else:
            r = rf"(.*?)({value.stop_regex})"

        return self.run(self, r, value.name, True, value.save_stop_text)

    def _get_find(self, value: Find):
        self.temperature = value.temperature
        self.top_p = value.top_p
        return self.run_find(self, value.regex, value.name)

    def _get_select(self, value: Select):
        # D10: only an allowed option counts, as a whole number / whole word;
        # longest first so "10" wins over "1"
        opts = sorted(value.options, key=len, reverse=True)
        alts = "|".join(regex.escape(o) for o in opts)
        if all(can_be_int(x) for x in value.options):
            r = rf"(?<!\d)({alts})(?!\d)"  # "100" is not "10", "15" is not "1"
        else:
            r = rf"(?i)(?<!\w)({alts})(?!\w)"  # "know" is not "no"; "YES" is "yes"
        res = self.run(self, r, value.name, False, False)
        if res in value.options:
            return res
        # case-insensitive hit: return the option's own spelling ("jack" -> "Jack")
        return next(o for o in value.options if o.lower() == res.lower())

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        """Send one request, return the reply text. Must set self.last_truncated."""
        raise NotImplementedError

    def _count_usage(self, prompt_tokens, completion_tokens, reasoning_tokens=0):
        """Add one request's usage to the run-wide class counters."""
        ModelAPI.token_in += prompt_tokens or 0
        ModelAPI.token_out += completion_tokens or 0  # includes reasoning
        ModelAPI.token_reasoning += reasoning_tokens or 0

    def _log_refusal(self, reason):
        """The provider refused / filtered the reply: it is treated as an empty reply (D8)."""
        tag = self.call_tag or (None, None, None)
        logging.warning(
            "LLM_REFUSAL reason=%s model=%s agent=%s query=%s",
            reason,
            self.model_name,
            tag[0],
            tag[2],
        )

    def _log_request(
        self,
        *,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        finish_reason,
        max_tokens,
        reasoning,
        response,
    ):
        """Append one JSON line per request to reasoning_log_path (if set)."""
        if not self.reasoning_log_path:
            return
        import datetime
        import json
        import os

        tag = self.call_tag or (None, None, None)
        record = {
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "agent": tag[0],
            "phase": tag[1],
            "query": tag[2],
            "model": self.model_name,
            "thinking": self.thinking,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "finish_reason": finish_reason,
            "max_tokens": max_tokens,
            "attempt": self.attempt,
            "reasoning": reasoning,
            "response": response,
        }
        os.makedirs(os.path.dirname(self.reasoning_log_path), exist_ok=True)
        with open(self.reasoning_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _effective_max_tokens(self, max_tokens):
        if self.thinking != "disabled":
            return THINKING_MAX_TOKENS
        return max_tokens

    def _request_with_retry(self, chat, temperature, top_p, max_tokens):
        """Decision D6: a reply cut off by the token limit is retried once with a note;
        if the retry is cut off too, the reply counts as empty (no answer)."""
        max_tokens = self._effective_max_tokens(max_tokens)
        tag = getattr(self, "call_tag", None) or (None, None, None)

        self.attempt = 1
        self.last_truncated = False
        text = self.request_api(chat, temperature, top_p, max_tokens)
        if not self.last_truncated:
            return text

        ModelAPI.truncated_retry += 1
        logging.warning(
            "TRUNCATED_RETRY max_tokens=%d agent=%s query=%s", max_tokens, tag[0], tag[2]
        )
        # copy: the note must not stay in the agent's chat history
        note = (
            TRUNCATION_RETRY_NOTE
            if self.truncation_pressure
            else TRUNCATION_RETRY_NOTE_SHORT
        )
        retry_chat = copy.deepcopy(chat)
        for message in reversed(retry_chat):
            if message["role"] == "user":
                message["content"] = message["content"] + "\n\n" + note
                break
        self.attempt = 2
        self.last_truncated = False
        text = self.request_api(retry_chat, temperature, top_p, max_tokens)
        self.attempt = 1
        if not self.last_truncated:
            return text

        ModelAPI.truncated_twice += 1
        logging.warning(
            "TRUNCATED_TWICE max_tokens=%d agent=%s query=%s (counts as no answer)",
            max_tokens,
            tag[0],
            tag[2],
        )
        return ""

    def run_find(self, lm, r, name):
        if lm.text_to_consume == "" and not lm.reply_received:
            tmp_chat = (
                lm.chat[:-1]
                if lm.chat[-1]["role"] == "assistant" and lm.chat[-1]["content"] == ""
                else lm.chat
            )
            lm.reply_received = True
            if self.api_assistant:
                # None (refusal / content filter) is treated as an empty reply
                lm.text_to_consume = (
                    self._request_with_retry(
                        tmp_chat, lm.temperature, lm.top_p, lm.max_tokens
                    )
                    or ""
                )
                lm.last_response = lm.text_to_consume
            else:
                tmp_chat = (
                    tmp_chat[:-1] if tmp_chat[-1]["role"] == "assistant" else tmp_chat
                )
                lm.text_to_consume = (
                    self._request_with_retry(
                        tmp_chat, lm.temperature, lm.top_p, lm.max_tokens
                    )
                    or ""
                )
                # full raw reply, kept so callers can re-parse it (e.g. last "Answer:")
                lm.last_response = lm.text_to_consume
                # strip the assistant prefix the model echoed (e.g. "Response: ",
                # "Rating (1 to 10): "), tolerant to markdown: "**Response:** ..."
                match = regex.match(
                    r"\s*" + self._marker_pattern(lm.prefix_text), lm.text_to_consume
                )
                if lm.prefix_text and match:
                    lm.text_to_consume = lm.text_to_consume[match.end() :]
                    lm.prefix_text = ""

        original_res = lm.text_to_consume
        match = regex.search(r, lm.text_to_consume)
        if match:
            res = match.group(0)
            lm._variables[name] = res
            return res, original_res
        else:
            raise ParseError(f"Regex {r} not found in {lm.text_to_consume}", lm=lm)

    def run(self, lm, r, name, is_gen, save_stop_text):
        if lm.text_to_consume == "" and not lm.reply_received:
            tmp_chat = (
                lm.chat[:-1]
                if lm.chat[-1]["role"] == "assistant" and lm.chat[-1]["content"] == ""
                else lm.chat
            )
            lm.reply_received = True
            if self.api_assistant:
                # None (refusal / content filter) is treated as an empty reply
                lm.text_to_consume = (
                    self._request_with_retry(
                        tmp_chat, lm.temperature, lm.top_p, lm.max_tokens
                    )
                    or ""
                )
                lm.last_response = lm.text_to_consume
            else:
                tmp_chat = (
                    tmp_chat[:-1] if tmp_chat[-1]["role"] == "assistant" else tmp_chat
                )
                lm.text_to_consume = (
                    self._request_with_retry(
                        tmp_chat, lm.temperature, lm.top_p, lm.max_tokens
                    )
                    or ""
                )
                # full raw reply, kept so callers can re-parse it (e.g. last "Answer:")
                lm.last_response = lm.text_to_consume
                # strip the assistant prefix the model echoed (e.g. "Response: ",
                # "Rating (1 to 10): "), tolerant to markdown: "**Response:** ..."
                match = regex.match(
                    r"\s*" + self._marker_pattern(lm.prefix_text), lm.text_to_consume
                )
                if lm.prefix_text and match:
                    lm.text_to_consume = lm.text_to_consume[match.end() :]
                    lm.prefix_text = ""

            # remove any prefix, if any
            p = lm.chat[-1]["content"].strip()
            if lm.text_to_consume.startswith(p):
                lm.text_to_consume = lm.text_to_consume[len(p) :]

        if regex.search(r, lm.text_to_consume):
            match = regex.match(r + r"(.*?)", lm.text_to_consume, regex.DOTALL)
            if match:
                # complete match
                match_res = match.group()
                if save_stop_text:
                    res = match.group()
                    lm.text_to_consume = lm.text_to_consume[len(match_res) :]
                else:
                    res = match.group(1)
                    lm.text_to_consume = lm.text_to_consume[len(match.group(1)) :]
            else:
                match = regex.findall(r, lm.text_to_consume, regex.DOTALL)[0]
                lm.text_to_consume = ""  # reset since this was a search of the response
                res = match
        elif is_gen:
            # not stop token
            res = lm.text_to_consume
            lm.text_to_consume = ""
        else:
            raise ParseError(f"Cant find {r} in {lm.text_to_consume}", lm=lm)
        return res


class OpenAIAPI(ModelAPI):
    """OpenAI Responses API (e.g. "gpt-6-astra", "gpt-5.5"). Key: OPENAI_API_KEY.

    Decision D8: thinking "disabled" -> reasoning effort "none" with temperature/top_p;
    otherwise the model's default reasoning effort and no sampling parameters.
    2026-12-17 (Mateusz): with thinking on, ask for reasoning summaries
    (reasoning.summary="auto"); the summary text is logged as `reasoning`. Raw reasoning
    is never returned. The Responses API takes no `seed`.
    """

    def __init__(self, model_name, seed):
        super().__init__(model_name, seed)
        from openai import OpenAI

        # requests are not streamed; long reasoning can exceed the SDK's default 10 min,
        # and every timed-out try would be retried and billed
        self.client = OpenAI(timeout=1800)

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        import openai

        @backoff.on_exception(
            backoff.expo,
            (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError),
            max_tries=8,
        )
        def responses_with_backoff(**kwargs):
            return self.client.responses.create(**kwargs)

        kwargs = dict(
            model=self.model_name,
            input=chat,  # role/content messages, system included
            max_output_tokens=max_tokens,  # includes reasoning tokens
        )
        if self.thinking == "disabled":
            kwargs.update(reasoning={"effort": "none"}, temperature=tmeperature, top_p=top_p)
        else:
            kwargs["reasoning"] = {"summary": "auto"}
        out = responses_with_backoff(**kwargs)

        status = getattr(out, "status", None)
        details = getattr(out, "incomplete_details", None)
        incomplete_reason = getattr(details, "reason", None) if status == "incomplete" else None
        # retry / counting happen in ModelAPI._request_with_retry (decision D6)
        self.last_truncated = incomplete_reason == "max_output_tokens"

        content, summaries, refused = "", [], False
        for item in getattr(out, "output", None) or []:
            item_type = getattr(item, "type", None)
            if item_type == "reasoning":
                for part in getattr(item, "summary", None) or []:
                    text = getattr(part, "text", None)
                    if text:
                        summaries.append(text)
            elif item_type == "message":
                for part in getattr(item, "content", None) or []:
                    part_type = getattr(part, "type", None)
                    if part_type == "output_text":
                        content += part.text or ""
                    elif part_type == "refusal":
                        refused = True

        # finish_reason logged in the same vocabulary as the other wrappers
        if self.last_truncated:
            finish_reason = "length"
        elif incomplete_reason == "content_filter":
            finish_reason = "content_filter"
        elif refused:
            finish_reason = "refusal"
        else:
            finish_reason = "stop"
        if finish_reason in ("content_filter", "refusal"):
            self._log_refusal(finish_reason)
            content = ""

        usage = getattr(out, "usage", None)
        reasoning_tokens = 0
        if usage is not None:
            tok_details = getattr(usage, "output_tokens_details", None)
            reasoning_tokens = getattr(tok_details, "reasoning_tokens", None) or 0
            self._count_usage(usage.input_tokens, usage.output_tokens, reasoning_tokens)
        self._log_request(
            prompt_tokens=usage.input_tokens if usage else None,
            completion_tokens=usage.output_tokens if usage else None,
            reasoning_tokens=reasoning_tokens,
            finish_reason=finish_reason,
            max_tokens=max_tokens,
            reasoning="\n\n".join(summaries),  # summary only; raw reasoning is hidden
            response=content,
        )
        return content

class OpenRouter(ModelAPI):
    def __init__(self, model_name, seed):
        super().__init__(model_name, seed)
        from os import getenv

        from openai import OpenAI

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=getenv("OPENROUTER_API_KEY"),
        )

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        import openai

        @backoff.on_exception(backoff.expo, openai.RateLimitError)
        def completions_with_backoff(**kwargs):
            return self.client.chat.completions.create(**kwargs)

        out = completions_with_backoff(
            model=self.model_name,
            messages=chat,
            temperature=tmeperature,
            top_p=top_p,
            seed=self.seed,
            max_tokens=max_tokens,
        )
        logging.info(f"OpenAI system_fingerprint: {out.system_fingerprint}")
        self.last_truncated = out.choices[0].finish_reason == "length"
        return out.choices[0].message.content


import json
import os


def append_token_usage(token_in, token_out, model, file_name):

    # Create a dictionary to append
    file_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "api_usage"
    )
    os.makedirs(file_path, exist_ok=True)
    file_path = os.path.join(file_path, f"{file_name}.json")

    if "gpt-4-turbo-2024-04-09" in model:
        cost_in = token_in * 10 / 1e6
        cost_out = token_out * 30 / 1e6
    elif "gpt-4-0613" in model:
        cost_in = token_in * 30 / 1e6
        cost_out = token_out * 60 / 1e6
    else:
        raise ValueError(f"Model {model} not supported")

    new_entry = {
        "token_in": token_in,
        "token_out": token_out,
        "cost_in": cost_in,
        "cost_out": cost_out,
        "total_cost": cost_in + cost_out,
        "model": model,
    }

    # Check if file exists and is not empty
    if os.path.isfile(file_path) and os.path.getsize(file_path) > 0:
        # Open the file in read/write mode
        with open(file_path, "r+") as file:
            file.seek(0, os.SEEK_END)  # Move the cursor to the end of file
            file.seek(
                file.tell() - 1, os.SEEK_SET
            )  # Move the cursor back by one character from the end
            file.write(
                ",\n" + json.dumps(new_entry) + "\n]"
            )  # Convert dict to JSON string and append
    else:
        # If the file does not exist or is empty, write a new list with one element
        with open(file_path, "w") as file:
            json.dump([new_entry], file, indent=4)


import uuid


class AzureOpenAIAPI(ModelAPI):
    def __init__(self, model_name, seed):
        super().__init__(model_name, seed)
        from openai import AzureOpenAI

        self.client = AzureOpenAI()
        self.random_name = str(uuid.uuid4())

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        import openai

        @backoff.on_exception(backoff.expo, openai.RateLimitError)
        def completions_with_backoff(**kwargs):
            return self.client.chat.completions.create(**kwargs)

        out = completions_with_backoff(
            model=self.model_name,
            messages=chat,
            temperature=tmeperature,
            top_p=top_p,
            seed=self.seed,
            max_tokens=max_tokens,
        )
        logging.info(f"OpenAI system_fingerprint: {out.system_fingerprint}")

        self.token_in = out.usage.prompt_tokens
        self.token_out = out.usage.completion_tokens

        append_token_usage(
            self.token_in, self.token_out, self.model_name, self.random_name
        )

        return out.choices[0].message.content


import os


class MistralAPI(ModelAPI):
    def __init__(self, model_name, seed):
        super().__init__(model_name, seed, api_assistant=False)
        from httpx import Client as HTTPClient
        from httpx import HTTPTransport
        from mistralai.client import MistralClient

        api_key = os.environ["MISTRAL_API_KEY"]
        self.client = MistralClient(api_key=api_key)

        http_proxies = [
            proxy
            for varname, proxy in os.environ.items()
            if varname.lower() == "http_proxy"
        ]
        https_proxies = [
            proxy
            for varname, proxy in os.environ.items()
            if varname.lower() == "https_proxy"
        ]
        all_proxies = [
            proxy
            for varname, proxy in os.environ.items()
            if varname.lower() == "all_proxy"
        ]
        proxies = {
            "http://": http_proxies[0] if len(http_proxies) > 0 else None,
            "https://": https_proxies[0] if len(https_proxies) > 0 else None,
            "all://": all_proxies[0] if len(all_proxies) > 0 else None,
        }

        self.client._client = HTTPClient(
            proxies=proxies,
            follow_redirects=True,
            timeout=self.client._timeout,
            transport=HTTPTransport(retries=self.client._max_retries),
        )

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        from mistralai.exceptions import MistralException

        @backoff.on_exception(backoff.expo, MistralException)
        def completions_with_backoff(**kwargs):
            return self.client.chat(**kwargs)

        from mistralai.models.chat_completion import ChatMessage

        if chat[-1]["role"] == "assistant":
            raise Exception(
                "Assistant should not be the last role in the chat for Mistral."
            )

        chat_mistral = [
            ChatMessage(role=entry["role"], content=entry["content"]) for entry in chat
        ]
        out = completions_with_backoff(
            model=self.model_name,
            messages=chat_mistral,
            temperature=tmeperature,
            top_p=top_p,
            random_seed=self.seed,
            max_tokens=max_tokens,
        )
        return out.choices[0].message.content


def _anthropic_error_is_transient(e):
    """Retry rate limits, overloads, server and connection errors; 4xx stops the run (D4).

    An error sent inside an already open stream (HTTP 200, SSE `event: error`) is a plain
    APIStatusError with status 200, so its error type decides, not the status code.
    """
    import anthropic

    if isinstance(e, anthropic.APIConnectionError):
        return True
    status = getattr(e, "status_code", None)
    if status == 429 or (status is not None and status >= 500):
        return True
    error_type = getattr(e, "type", None)
    body = getattr(e, "body", None)
    if error_type is None and isinstance(body, dict):
        inner = body.get("error")
        error_type = inner.get("type") if isinstance(inner, dict) else body.get("type")
    return error_type in {"overloaded_error", "rate_limit_error", "api_error"}


class AnthropicAPI(ModelAPI):
    """Anthropic Messages API (e.g. "claude-sonnet-5-5"). Key: ANTHROPIC_API_KEY.

    Decision D8: no temperature/top_p (Claude 5.x rejects sampling parameters); thinking
    mapped per model; always streamed (the SDK refuses large non-streaming max_tokens).
    2026-12-17 (Mateusz): with thinking "enabled", ask for thinking summaries
    (display="summarized"); the summary text is logged as `reasoning`. Raw reasoning is
    never returned.
    """

    def __init__(self, model_name, seed):
        super().__init__(model_name, seed, api_assistant=False)
        from anthropic import Anthropic

        self.client = Anthropic()

    def _thinking_param(self):
        """`thinking` request field for llm.thinking, or None to omit it (D8)."""
        if self.thinking is None:
            return None
        if self.thinking == "enabled":
            return {"type": "adaptive", "display": "summarized"}
        if self.thinking == "disabled":
            name = self.model_name.lower()
            if "sonnet-5-5" in name:
                return {"type": "between_tools"}
            if "opus-5" in name:
                raise ValueError(
                    f"{self.model_name}: thinking cannot be disabled on this model"
                )
            return {"type": "disabled"}
        raise ValueError(f"Unknown thinking setting: {self.thinking!r}")

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        import anthropic

        thinking = self._thinking_param()  # raises before any request is sent
        system = "\n\n".join(m["content"] for m in chat if m["role"] == "system")
        messages = [m for m in chat if m["role"] != "system"]
        if messages and messages[-1]["role"] == "assistant":
            raise Exception(
                "Assistant should not be the last role in the chat for Anthropic."
            )
        kwargs = dict(model=self.model_name, messages=messages, max_tokens=max_tokens)
        if system:
            kwargs["system"] = system
        if thinking is not None:
            kwargs["thinking"] = thinking

        @backoff.on_exception(
            backoff.expo,
            (anthropic.APIStatusError, anthropic.APIConnectionError),
            max_tries=8,
            giveup=lambda e: not _anthropic_error_is_transient(e),
        )
        def stream_with_backoff():
            with self.client.messages.stream(**kwargs) as stream:
                return stream.get_final_message()

        out = stream_with_backoff()
        stop_reason = out.stop_reason
        # retry / counting happen in ModelAPI._request_with_retry (decision D6)
        self.last_truncated = stop_reason == "max_tokens"
        # a reply may start with a thinking block: keep text blocks only
        content = "".join(
            block.text for block in out.content if getattr(block, "type", None) == "text"
        )
        # thinking blocks carry the summary (display="summarized"); empty when omitted
        summary = "\n\n".join(
            getattr(block, "thinking", "") or ""
            for block in out.content
            if getattr(block, "type", None) == "thinking"
        ).strip()
        if stop_reason == "refusal":
            self._log_refusal(stop_reason)
            content = ""

        usage = out.usage
        if usage is not None:
            # thinking is billed inside output_tokens; the API does not split it out
            self._count_usage(usage.input_tokens, usage.output_tokens, 0)
        self._log_request(
            prompt_tokens=usage.input_tokens if usage else None,
            completion_tokens=usage.output_tokens if usage else None,
            reasoning_tokens=None,
            finish_reason=stop_reason,
            max_tokens=max_tokens,
            reasoning=summary,  # summary only; raw reasoning is hidden
            response=content,
        )
        return content


class EmptyCompletionError(RuntimeError):
    """The server answered without any completion."""


class DeepSeekAPI(ModelAPI):
    """DeepSeek via its OpenAI-compatible endpoint.

    Model name in config: "deepseek-<model>", e.g. "deepseek-chat" or "deepseek-reasoner"
    (passed to the API verbatim). Key: DEEPSEEK_API_KEY. Base URL can be overridden
    with DEEPSEEK_BASE_URL.
    """

    def __init__(self, model_name, seed):
        # api_assistant=False: never send a trailing assistant message (prefill),
        # pathfinder strips the assistant prefix from the reply instead.
        super().__init__(model_name, seed, api_assistant=False)
        from os import getenv

        from openai import OpenAI

        self.client = OpenAI(
            base_url=getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            api_key=getenv("DEEPSEEK_API_KEY"),
        )

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        import openai

        @backoff.on_exception(
            backoff.expo,
            (
                openai.RateLimitError,
                openai.APIConnectionError,
                openai.InternalServerError,
                EmptyCompletionError,
            ),
            max_tries=8,
        )
        def completions_with_backoff(**kwargs):
            out = self.client.chat.completions.create(**kwargs)
            if out is None or not out.choices:
                logging.warning("EMPTY_COMPLETION model=%s", self.model_name)
                raise EmptyCompletionError(f"{self.model_name}: reply without choices")
            return out

        extra = {}
        if self.thinking is not None:
            extra["extra_body"] = {"thinking": {"type": self.thinking}}

        out = completions_with_backoff(
            model=self.model_name,
            messages=chat,
            temperature=tmeperature,
            top_p=top_p,
            max_tokens=max_tokens,
            **extra,
        )
        finish_reason = out.choices[0].finish_reason
        # retry / counting happen in ModelAPI._request_with_retry (decision D6)
        self.last_truncated = finish_reason == "length"
        reasoning_tokens = 0
        if out.usage is not None:
            details = getattr(out.usage, "completion_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", None) or 0
            self._count_usage(
                out.usage.prompt_tokens, out.usage.completion_tokens, reasoning_tokens
            )
        message = out.choices[0].message
        content = message.content or ""
        reasoning = getattr(message, "reasoning_content", None) or (
            (message.model_extra or {}).get("reasoning_content") or ""
        )
        self._log_request(
            prompt_tokens=out.usage.prompt_tokens if out.usage else None,
            completion_tokens=out.usage.completion_tokens if out.usage else None,
            reasoning_tokens=reasoning_tokens,
            finish_reason=finish_reason,
            max_tokens=max_tokens,
            reasoning=reasoning,
            response=content,
        )
        return content


class OllamaAPI(ModelAPI):
    """Local model served by Ollama, through its native /api/chat endpoint.

    Model name in config: "ollama-<ollama model tag>", e.g. "ollama-qwen3.5:9b"
    (the "ollama-" prefix is stripped). Server URL: OLLAMA_HOST (default
    http://localhost:11434). Context window: OLLAMA_NUM_CTX (default 32768) -
    Ollama's own default is a few thousand tokens and it silently cuts longer prompts.
    """

    def __init__(self, model_name, seed):
        super().__init__(model_name, seed, api_assistant=False)
        from os import getenv

        import httpx

        host = getenv("OLLAMA_HOST", "http://localhost:11434")
        if not host.startswith("http"):
            host = "http://" + host
        self.client = httpx.Client(base_url=host, timeout=httpx.Timeout(3600.0))
        self.num_ctx = int(getenv("OLLAMA_NUM_CTX", "32768"))
        # Same meaning as DeepSeekAPI.thinking, set from config llm.thinking:
        # "enabled" | "disabled" | None (model default) | "low"/"medium"/"high" (gpt-oss).
        self.thinking = None
        self.reasoning_log_path = None
        self.call_tag = None
        # Thinking tokens count towards num_predict; GovSim's 1000-token limits are too
        # small for reasoning models. Capped so prompt + reply still fit in num_ctx.
        self.min_max_tokens = 16384
        # Phases (call_tag[1]) where thinking is switched off, e.g.
        # OLLAMA_NO_THINK_PHASES=cognition_retrieve,cognition_refelct (memory scoring
        # and reflection gain nothing from thinking but dominate the call count).
        self.no_think_phases = {
            p.strip() for p in getenv("OLLAMA_NO_THINK_PHASES", "").split(",") if p.strip()
        }

    def _think_param(self):
        if self.thinking is None:
            return None
        t = str(self.thinking).lower()
        if t in ("enabled", "true"):
            return True
        if t in ("disabled", "false"):
            return False
        return t  # effort level, e.g. "low" for gpt-oss

    def request_api(self, chat, tmeperature, top_p, max_tokens):
        import httpx

        @backoff.on_exception(
            backoff.expo, (httpx.TransportError, httpx.HTTPStatusError), max_tries=8
        )
        def chat_with_backoff(payload):
            r = self.client.post("/api/chat", json=payload)
            r.raise_for_status()
            return r.json()

        num_predict = min(max(max_tokens or 0, self.min_max_tokens), self.num_ctx)
        payload = {
            "model": self.model_name,
            "messages": chat,
            "stream": False,
            "options": {
                "temperature": tmeperature,
                "top_p": top_p,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": num_predict,
            },
        }
        think = self._think_param()
        phase = (self.call_tag or (None, None, None))[1]
        if think is not None and phase in self.no_think_phases:
            # gpt-oss cannot turn thinking off; its minimum is "low".
            think = "low" if isinstance(think, str) else False
        if think is not None:
            payload["think"] = think

        out = chat_with_backoff(payload)
        message = out.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("thinking") or ""
        prompt_tokens = out.get("prompt_eval_count")
        completion_tokens = out.get("eval_count")
        finish_reason = out.get("done_reason")

        tag = self.call_tag or (None, None, None)
        if finish_reason == "length":
            logging.warning(
                "TRUNCATED reply (done_reason=length, num_predict=%d) agent=%s query=%s",
                num_predict,
                tag[0],
                tag[2],
            )
        # Ollama cuts prompts longer than num_ctx; warn well before that.
        if prompt_tokens is not None and prompt_tokens >= 0.75 * self.num_ctx:
            logging.warning(
                "PROMPT NEAR CONTEXT LIMIT (prompt=%d, num_ctx=%d) agent=%s query=%s",
                prompt_tokens,
                self.num_ctx,
                tag[0],
                tag[2],
            )
        ModelAPI.token_in += prompt_tokens or 0
        ModelAPI.token_out += completion_tokens or 0  # includes thinking

        if self.reasoning_log_path:
            import datetime
            import json
            import os

            record = {
                "time": datetime.datetime.now().isoformat(timespec="seconds"),
                "agent": tag[0],
                "phase": tag[1],
                "query": tag[2],
                "model": self.model_name,
                "thinking": self.thinking,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": None,  # Ollama does not report it separately
                "finish_reason": finish_reason,
                "max_tokens": num_predict,
                "reasoning": reasoning,
                "response": content,
            }
            os.makedirs(os.path.dirname(self.reasoning_log_path), exist_ok=True)
            with open(self.reasoning_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return content
