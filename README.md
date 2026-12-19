# QwenJarvis

My own version of Jarvis, running on Qwen. It lives on your PC, you type what you want, and it either answers you or opens Chrome and does it.

I wanted something that costs basically nothing to run. It uses a local model through [Ollama](https://ollama.com), so there's no API key and no monthly bill. It's not trying to be the smartest AI out there, just a quick helping hand that most people could run on the computer they already have.

(Not related to OpenJarvis or the other Jarvis projects, and not made by the Qwen team.)

![Benchmark: questions average 0.7 seconds, weather 2.7, Wikipedia 3.4 and browser tasks 13.5. The 7b model writes 54 tokens per second and needs 5.2 GB, the 14b writes 6 and needs 11.1 GB.](images/benchmark.png)

## Stuff it can do

- Use Chrome for you: `go to https://news.ycombinator.com and tell me the title of the first post`
- Answer questions, check the weather, look stuff up on Wikipedia
- Go through your unread Outlook mail and tell you what actually matters
- Write emails for you. It puts the draft in Outlook and waits. **Nothing sends until you type `approve send`**
- Give you a morning briefing with the weather, your inbox and what's due
- Keep track of deadlines
- Talk out loud, if you turn that on
- Take commands from your phone through a Discord bot (optional, and it ignores everyone except you)

## How it works

Opening a browser is slow, so it's the last thing JARVIS tries. Simple rules look at your message first. If it's the weather or Wikipedia, it just calls a free API. If it's a normal question, the local model answers. Chrome only opens when it has to.

When a browser task works, it saves the steps, so next time it goes straight there.

Small models get stuck a lot. If JARVIS keeps repeating the same thing, it takes a screenshot, asks Gemini what's on the page and tries one more time. If that doesn't work, it quits and tells you instead of clicking around forever.

## What you need

- Windows 11
- Python 3.11+
- Chrome
- [Ollama](https://ollama.com)

It asks which model you want when it starts:

- `qwen2.5:7b` (option 2) if your card has less than 12 GB. This is the one to use on my 10 GB Arc B570. That Hacker News task took about 20 seconds.
- `qwen2.5:14b` (option 1) if you have 12 GB or more. It's smarter, but it needs about 11 GB, so on my card it spills over and a browser task takes minutes.

I haven't tried it without a graphics card. It should run, but expect it to be slow.

## Setup

1. Download or clone this repo
2. Copy `.env.example` and name the copy `.env` (you can leave everything in it alone)
3. Make a folder called `data` inside `core`, copy `profile.example.json` into it, rename it `profile.json` and put your own info in
4. Run `run_jarvis.bat`

The first run takes a few minutes because it installs everything and downloads the model. It opens its own Chrome window. Sign in to Outlook and Google there once if you want the email and Gemini parts.

## Commands

You can just type like a normal person, but these work too:

```
/mail triage                      go through unread mail
/mail compose <who> | <about>     write an email
approve send                      send the draft
discard draft                     delete the draft
/briefing                         morning briefing
/deadlines                        what's due
/gemini <question>                ask Gemini
/vision                           have Gemini look at the page
/audit                            check the setup
/diagnostics                      test everything
```

`help` shows the rest.

## Privacy

Your profile, settings and history stay on your PC, and they're in the `.gitignore` so you can't upload them by accident.

It's not fully offline though. If it gets stuck, it sends a screenshot of that page to Gemini through your own Google account. Email drafts go to Gemini too, to check the tone. Weather, Wikipedia, searches and the voice also need internet.

It never types or saves your passwords. If Chrome already filled in your login, it can click the sign in button. To turn that off, set `JARVIS_SSO_AUTOCLICK=false` in `.env`.

## Known problems

- I've only run this on my own PC, so something might break on yours
- The 7b model gets simple stuff wrong sometimes. Be specific: "title of the first post" works, "top post" got me the wrong one. Read your emails before you approve them
- It can't do captchas. It stops and asks you to do it
- The Outlook and Gemini parts use the normal websites, so they can break when those sites change. Make sure you're okay with Google's terms before using the Gemini part

## Tests

```
.venv\Scripts\python -m tests.test_offline
.venv\Scripts\python -m tests.e2e_outlook_send
```

The first one is 258 checks and doesn't need internet or a model. The second one opens Chrome and sends an email on a fake Outlook page, so nothing real gets sent.

## License

MIT, do what you want with it.

Uses [browser-use](https://github.com/browser-use/browser-use), [Ollama](https://ollama.com), [edge-tts](https://github.com/rany2/edge-tts) and [discord.py](https://github.com/Rapptz/discord.py).
