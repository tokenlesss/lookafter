# lookafter

Building your first AI agent? Run it with lookafter, and see what it's doing. lookafter also stops it before it loops forever or runs up a bill.

<video src="https://github.com/user-attachments/assets/84a12397-b63b-4d9b-92ac-4c73d577550e" controls width="720">
  <a href="https://github.com/user-attachments/assets/84a12397-b63b-4d9b-92ac-4c73d577550e"><img src="https://raw.githubusercontent.com/tokenlesss/lookafter/main/docs/video.png" alt="Watch the video, 46 seconds: lookafter shows what an AI agent does and what it costs, and stops it when it loops." width="720"></a>
</video>

```
pip install lookafter
lookafter run agent.py
```

Install it where your agent's packages are, not with `pipx` or `uv tool`. With uv, that's `uv add lookafter` and `uv run lookafter run agent.py`.

**If `pip` ends in an error,** as it does on many Macs ("command not found: pip" or "externally-managed-environment"), make a place for your project's packages first. Type this in your project's folder:

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install lookafter
```

Then install the packages that your agent needs there too, such as `pip install openai`. In a new terminal, type the `source` line again.

"No matching distribution found" means that your Python is too old. lookafter needs Python 3.11 or newer, and the one that comes with Apple's developer tools is 3.9. Get a new one from [python.org](https://www.python.org/downloads/), delete the `.venv` folder, and begin again in a new terminal.

Nothing in your code changes, and there is no account to make. If you'd rather have it on every time, put two lines at the top of your program instead:

```python
import lookafter
lookafter.start()
```

No key at hand? `lookafter demo` shows it stopping a pretend agent that is stuck.

## What you see

```
lookafter  step 2  claude-haiku-4-5  1.3s, 685 tokens, $0.0009
         says: Let me look at the file.
         -> read_file({"path": "notes.txt"})
         <- read_file: Error: notes.txt not found
```

`->` is a tool your agent called, and `<-` is what the tool gave back.

**When a run ends early,** because it crashed, was refused or got stuck, `lookafter why` says what ended it and what to try:

```
What ended it: look at step 1.

  What happened: The model called read_file with the same arguments 6 times from step 1 on, and got the same error each time: Error: notes.txt not found
  Why: What it asked for doesn't exist.
  What to try: Give the model a way to look up what exists first, and say in the error what to try instead.
```

It works from the recording, without calling a model, so it costs nothing. When a run ends normally with a wrong answer, lookafter can't tell where that began. `lookafter why "wrong words"` then shows where those words first came from: a tool, your own text or the model.

**In your browser,** `lookafter watch agent.py` runs your agent and shows each step as it happens. `lookafter watch` alone shows the runs you already have. Only your computer can open the page.

## What it does

- **Stops loops.** If your agent makes the same tool call and gets the same result 6 times in a row, lookafter stops it before the next paid call and tells you which tool to look at. That also works when the AI service keeps the conversation, as with Anthropic's tool runner.
- **Stops surprise bills.** By default a run stops after about $1 or 200 model calls, and all of today's runs in the same folder stop at about $10 together. Raise any of them: `lookafter run --max-usd 5 agent.py`, or `lookafter.start(max_usd=5, max_usd_per_day=20, max_calls=1000)`.
- **Points out the usual first mistakes.** Your program ended before it sent back a tool's result, the model called a tool that doesn't exist or left out an argument, it can't remember because each call holds one message, the conversation is nearly full, or one tool's results are most of what you pay for.
- **Warns about a key in your code.** If your API key is written in a `.py` file next to your program, it names the file and the line, before you share it.
- **Finds savings.** With the Anthropic API, it says how much cheaper the run would have been with prompt caching, and how to turn that on. `lookafter spend` adds up each day.
- **Limits what your tests can spend.** `lookafter run --max-usd 2 -m pytest tests/evals` makes no more paid calls after about $2, and the tests that needed one fail. This doesn't work yet when the tests run in several processes, as with `pytest -n`: lookafter doesn't see their calls.
- **Explains errors.** A refused key, a retired model, no credit, a missing tool result: you get the cause and what to do, in plain words. For a retired model it lists the ones your key can use. When your own program crashes on an answer, it says why.
- **Makes re-runs free.** With `lookafter run --replay agent.py` or `lookafter.start(replay=True)`, a request that is exactly the same as last time gets the saved answer, with no call and no cost.
- **Keeps the full story.** The last run is in `.lookafter/last.md`. Read it with `lookafter`, or ask your coding agent to read it. `lookafter runs` lists the last 100 runs, and `lookafter compare` shows what a bad one did differently from a good one.

## Is it the right tool?

| What you need | What to use |
|---|---|
| Stop one run of a Python agent at an amount of money, a number of calls or a loop, without changing its code | `lookafter run --max-usd 5 agent.py` |
| See what an agent did, step by step, without an account | `lookafter run agent.py`, then `lookafter` or `lookafter watch` |
| Try it once, without adding it to your project | `uv run --with lookafter lookafter run agent.py` |
| Limit what a whole account spends in a month | Your provider's own limits. They count for a project or an account, not for one run, so use both |
| One budget for many users or servers | A gateway, such as LiteLLM |
| Watch a live service, with alerts and shared dashboards | Langfuse, Logfire, LangSmith or Sentry |

## Good to know

- It's tested with the Anthropic, OpenAI, Google Gen AI, Mistral, Groq, Ollama and LiteLLM packages, and with LangChain, the OpenAI Agents SDK and Pydantic AI. Models on Amazon Bedrock (with `boto3`, or the Anthropic and LangChain packages) and Claude on Google Vertex work too, but are newer. The tests use a stand-in for each service.
- **The limits only count calls that lookafter can see:** the ones made with `httpx2`, `httpx`, `aiohttp`, `requests` or `boto3`. When it sees none, it says so at the end.
- **It can't see these yet, so its limits don't work for them:** Cohere's package, DSPy, Mistral's conversations, OpenAI's old completions API, the Claude Agent SDK, calls made with `urllib` or gRPC, and calls in a separate program that yours starts, such as with `subprocess` or `multiprocessing` with `spawn`. Copies made with `fork` are watched, and each one counts its own limits.
- Costs are estimates. When the price isn't known, lookafter says so, and then only the call limit protects you. That also happens with streamed answers from OpenAI's chat API, for example in LangGraph and LlamaIndex: they only report their tokens when your program sends `stream_options={"include_usage": True}`. A model on your own computer counts as free. A gateway there, such as a LiteLLM proxy, looks the same to lookafter: when it gives a paid model a name of its own, the money limit doesn't count it. The same goes for an answer that your program reads from `response.raw` with `requests`: the call counts, but its cost shows as unknown. Your provider's own spending limit is still worth setting.
- The recordings and the saved answers hold your prompts and answers. They stay on your computer, in the `.lookafter` folder, which Git ignores. lookafter removes your API keys and other text that looks like a key, but no program recognises every secret, and other private data stays in. So don't share that folder.
- Limits for `lookafter run` go before the file name: `lookafter run --max-calls 20 agent.py`.
- What lookafter reads, writes and sends, and how to report a security problem: [SECURITY.md](https://github.com/tokenlesss/lookafter/blob/main/SECURITY.md).
- In a notebook, all cells count as one run until `lookafter.start()` runs again.
- It is made for building and testing. For a live service, set `LOOKAFTER=off`, or raise the limits.

## Usage counts

lookafter can count which of its features you use. This is off unless you turn it on with `lookafter usage on`, and nothing is sent yet, because there is nowhere to send it.

`lookafter usage` shows every name it would count and the exact report. It holds whole numbers, the versions of lookafter and Python, and your system, such as Windows. It never holds prompts, answers, code, keys, file names, model names or an ID. `lookafter usage off` deletes everything, and `DO_NOT_TRACK=1` keeps it off.

This is an early version, so names and output may still change. MIT licence.

## Disclaimer

lookafter comes as is, without any warranty. You use it at your own risk. As far as the law allows, its author isn't liable for any damage or loss that comes from using it. lookafter can miss a call or get a cost wrong, so set a spending limit at your AI provider too. The full terms are in the [LICENSE](https://github.com/tokenlesss/lookafter/blob/main/LICENSE) file.
