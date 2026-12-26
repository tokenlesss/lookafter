# Security

For people who have to decide whether lookafter may be used, and for people who found a problem in it.

## What lookafter does on your computer

lookafter runs inside your own program. To see model calls, it wraps the function that sends a request in `httpx`, `httpx2`, `aiohttp`, `requests` and `boto3`, the packages that AI libraries use to make calls. So it can see what those calls hold, including your API key. This is what it does with that:

| | |
|---|---|
| **Sends** | Nothing about you or your program goes anywhere. There is no account, no server of ours and no update check. The only request it ever adds goes to your own AI provider: when a model isn't available, it asks that provider which ones are, with the same key. |
| **Writes** | Only in the `.lookafter` folder where you start your program: the recording of each run, what each day cost, and saved answers for free re-runs. Git ignores that folder. The last 100 runs are kept. Only if you turn usage counts on, they are kept in `~/.config/lookafter`. |
| **Keeps private** | The API keys your calls use, and other text that looks like a key or a password, are removed before anything is written. It can miss some: a password shorter than 8 characters, with spaces, or made only of digits or only of letters; one in a cookie, in `curl -u`, in the middle of a sentence, or behind a short name such as `pwd`; and a key of an unknown form that your program doesn't use itself and that has no name like `api_key` or `password` in front of it. Prompts, answers and tool results are kept, because they are what you need to find a mistake. So treat the folder as private, and delete it when you don't need it. |
| **Reads** | Your program, and the `.py` files next to it, to warn you when an API key is written in one of them. |
| **Starts** | No other programs, with one exception that you ask for: `lookafter watch` opens your browser, and `lookafter watch agent.py` also starts your program. Its page is served on your own computer (`127.0.0.1`), only that computer can open it, and it needs a key that is in the link. |

Python itself can list every connection, changed file and started program. [`tests/test_touches.py`](tests/test_touches.py) uses that to compare a program with and without lookafter, and it runs before every release.

Usage counts are off. They stay off unless a person turns them on with `lookafter usage on`, and they never hold text, names or an ID.

`LOOKAFTER=off` turns all of lookafter off, without changing your program.

## How it's built

- MIT licence, with the full source on GitHub.
- Releases are built on GitHub from a tag and go to PyPI without a stored password. PyPI shows a [signed record](https://pypi.org/project/lookafter/#files) of the source each file was built from.
- A person approves each release by hand before it goes to PyPI. There is at most one release a week, except for urgent fixes.
- One direct dependency, `genai-prices`, a price list. It brings 11 more packages with it, such as `httpx2` and `pydantic`.
- Tests run on Linux, macOS and Windows, and every Monday against the newest AI packages.
- One person looks after it. It's an early version, below 1.0.

## Report a problem

Please don't open a public issue. Use [Report a vulnerability](https://github.com/tokenlesss/lookafter/security/advisories/new), which only the maintainer can see. You get a first answer within 14 days. Fixes go into the newest version only. Once a fix is out, the problem is described in the changelog, with credit to you if you want it.
