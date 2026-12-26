"""Plain explanations for the errors people meet first when they build an agent."""

from __future__ import annotations

import re

_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "googleapis": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY", "mistral": "MISTRAL_API_KEY"}

# (statuses or None for any, pattern in the error body, explanation). The first match wins.
_RULES: list[tuple[set[int] | None, str, str]] = [
    (None, r"credit balance is too low|insufficient_quota|exceeded your current quota|insufficient credits|billing_not_active", "The account has no credit left. Trying again won't help. Add credit on the provider's billing page."),
    ({400, 403, 404}, r"organization must be verified", "Your key is fine. OpenAI wants your organization verified before it may use this model or stream it. Verify it on OpenAI's settings page, or use another model."),
    ({401, 403}, r"security token.{0,40}(expired|invalid)|ExpiredToken", "Your AWS sign-in has expired or isn't complete. Sign in again, for example with: aws sso login"),
    ({403}, r"not authorized to perform.{0,20}bedrock:", "Your AWS user isn't allowed to call this model. Ask the person who manages the account for the permission bedrock:InvokeModel, and bedrock:InvokeModelWithResponseStream for streams."),
    ({403}, r"access to the model with the specified model ID", "Your AWS account can't use this model yet. Ask for access to it in the Amazon Bedrock console, in the region your program uses."),
    ({400}, r"on-demand throughput isn.t supported", "Amazon offers this model only through an inference profile. Put your area in front of the model's name, such as us. or eu. or global."),
    ({401, 403}, r"", "The API key was refused. Check that {key} holds a current key for {host}, with no spaces or quotes around it, and that it is set in the same terminal or .env file your program uses."),
    ({400, 422}, r"tool_use.{0,40}ids? (were|was) found without|tool_calls.{0,40}must be followed by tool messages|No tool output found for function call|unexpected.{0,20}tool_use_id|function response parts", "Every tool call must be answered in the very next message. First add the model's message to the conversation exactly as it came back, then add one result for each tool call id, even if the tool failed."),
    ({400, 413}, r"prompt is too long|maximum context length|context_length_exceeded|request_too_large|too many tokens|exceeds the maximum number of tokens", "The conversation is too long for this model. Shorten or summarise old messages, and cut long tool results before you add them."),
    ({400}, r"missing a .?thought_signature", "Gemini wants its own message back unchanged. Add the whole model message to the conversation as it came, with its thought_signature, instead of building a new one from the tool's name and arguments."),
    ({400}, r"thinking.{0,60}blocks.{0,60}cannot be modified", "Send the model's last message back exactly as it came, with its thinking parts. Don't edit, trim or rebuild it."),
    ({400}, r"without its required( following)? (item|.{0,3}reasoning)", "A reasoning item and the item after it belong together. Add everything in response.output to the conversation, not only the tool call or the text."),
    ({400}, r"temperature.{0,40}does not support|Only the default \(1\) value is supported", "This model has a fixed temperature. Remove temperature from your request."),
    ({400}, r"role .{0,3}tool.{0,5} must be a response to a prec", "A tool result came without the tool call it answers. Keep the model's message with tool_calls just before it, also when you shorten old messages."),
    ({400}, r"does not support tools", 'This model can\'t call tools. Pick one that can: on ollama.com, look for the "tools" label.'),
    ({400}, r"content management policy|content_filter", "The provider's content filter blocked this request. Reword the prompt, and check whether a tool result holds the text that set it off."),
    ({400, 422}, r"max_completion_tokens", "This model wants max_completion_tokens instead of max_tokens."),
    ({400}, r"max_tokens.{0,20}must be greater than.{0,5}thinking\.budget_tokens", "max_tokens has to hold the thinking and the answer together. Raise max_tokens above budget_tokens, or lower budget_tokens."),
    ({400, 422}, r"max_tokens.{0,30}(required|missing)", "This API needs max_tokens, the longest answer you will accept. Try max_tokens=2000."),
    ({400, 422}, r"max_tokens.{0,80}(maximum|greater|>)", "max_tokens is higher than this model allows. Lower it."),
    ({400, 422}, r"(input_schema|invalid schema|function_declarations|tools\.\d+)", "One of your tool descriptions isn't in the form this API accepts. The error text names the tool and the field."),
    ({400, 422}, r"roles must alternate|first message must|at least one message|messages.{0,40}(non-empty|must not be empty|too short)", "The list of messages isn't in the form this API accepts. It must not be empty, and it must start with a user message that has text."),
    ({429}, r"", "Too many requests or tokens in a short time. Wait a little, send fewer at once, or make each request shorter."),
    ({500, 502, 503, 504, 529}, r"", "The provider is overloaded or has a problem. Your code is probably fine. Wait and try again."),
]


def is_missing_model(status: int, body: str) -> bool:
    return status in (400, 404) and bool(re.search(r"model", body, re.I)) and bool(
        re.search(r"not_found|not found|does not exist|no longer|deprecated|retired|invalid model|not a valid model|decommissioned|identifier is invalid", body, re.I)
    )


def explain(status: int, body: str, host: str) -> str:
    key = next((v for k, v in _KEYS.items() if k in host), "your API key setting")
    for statuses, pattern, advice in _RULES:
        if (statuses is None or status in statuses) and re.search(pattern, body, re.I | re.S):
            return advice.format(key=key, host=host)
    return ""


def explain_connection(error: BaseException, host: str) -> str:
    name = type(error).__name__
    if "Timeout" in name:
        return "No answer in time. The model may be slow or your connection may be down. A longer timeout or streaming can help."
    if "Connect" in name:
        if host.split(":")[0] in ("localhost", "127.0.0.1", "::1"):
            return f"Nothing is listening on {host}. Start your local model server first (for Ollama: ollama serve)."
        return f"Couldn't reach {host}. Check your internet connection and the base URL."
    return ""
