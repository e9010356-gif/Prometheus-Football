"""A small language model that runs on this computer (Day 40).

Nothing is sent to anybody, it works without the internet, and it costs nothing. It decides nothing, either: it gets
sentences that are true already and says them in other words (teller.py). Every later version of Prometheus can use it in
the same way, whatever model is inside.

It takes two files, and get_model.py brings both into the folder models/:

  the model     one large file (.gguf)
  the program   llama-server of llama.cpp, which runs such a model on a normal processor. It waits for questions at an address
                that only this computer can reach, and it stops together with us

  MODELS         two that are small enough, and where they come from
  find_model()   are both here?
  LanguageModel  starts the program, asks the model, and stops it again:
                     with LanguageModel(*find_model()) as model: model.ask(...)
"""
import http.client
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

FOLDER = "models"
PROGRAM = "llama-server.exe" if sys.platform == "win32" else "llama-server"
LONGEST = 300   # seconds: it starts in a few, but a slow or busy computer may need minutes for the first answer
ROOM = 4096     # tokens that the model can have in mind: the rules, the examples and one change need about 900
ANSWER = 160    # tokens of an answer, at most. That is about 100 words
NOT_FOUND = 0xC0000135  # so Windows says that a program needs a file (.dll) that is not on this computer
WINDOWS_PART = "https://aka.ms/vs/17/release/vc_redist.x64.exe (Microsoft Visual C++ Redistributable)"


class Model(NamedTuple):
    title: str
    size: str
    address: str
    sha256: str  # of the file, so that it is this one and complete


# Both are free for every use (Apache License 2.0). They are stored with 4 bits per number, so they fit into 4 GB of memory.
MODELS = {
    "qwen": Model("Qwen3.5 4B", "3.0 GB",
                  "https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/main/Qwen_Qwen3.5-4B-Q4_K_M.gguf",
                  "13c16f426047e2de38cd075bdade4a7bcbc8c774384876f677740cda65f8a983"),
    "gemma": Model("Gemma 4 E2B", "3.1 GB",
                   "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
                   "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8")}


def find_model(folder=FOLDER):
    """The program and the model in this folder: (path, path). None: one of them is not here. Of several models the first."""
    programs, models = sorted(Path(folder).rglob(PROGRAM)), sorted(Path(folder).glob("*.gguf"))
    return (str(programs[0]), str(models[0])) if programs and models else None


def title_of(path):
    """What people call a model: "Qwen3.5 4B". One that is not in MODELS goes by the name of its file."""
    file = Path(path).name
    return next((model.title for model in MODELS.values() if model.address.endswith(f"/{file}")), Path(path).stem)


def free_port():
    """An address on this computer that nobody uses."""
    with socket.socket() as one:
        one.bind(("127.0.0.1", 0))
        return one.getsockname()[1]


class LanguageModel:
    """A model that is running. It has to be closed again, or used with `with`."""

    def __init__(self, program, model):
        """program, model: both paths of find_model(). The program may also be a list: a command with its words."""
        port = str(free_port())
        self.title, self.address = title_of(model), f"http://127.0.0.1:{port}"
        command = [*([program] if isinstance(program, str) else program), "--model", model, "--host", "127.0.0.1", "--port", port,
                   "--offline", "--ctx-size", str(ROOM), "--parallel", "1", "--reasoning", "off", "--no-ui", "--log-disable"]
        hidden = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        self.running = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, **hidden)
        try:
            self.wait()
        except BaseException:
            self.close()
            raise

    def wait(self):
        """Until the model is loaded."""
        end = time.monotonic() + LONGEST
        while time.monotonic() < end:
            code = self.running.poll()
            if code is not None:
                raise RuntimeError(f"the program of the language model stopped at once (code {code}). " + (
                    f"Windows misses a part that it needs. It is free: {WINDOWS_PART}" if code == NOT_FOUND else
                    "Perhaps the model is not complete. Delete it in models/, and get it again: python get_model.py"))
            try:
                with urllib.request.urlopen(f"{self.address}/health", timeout=5):
                    return
            except (urllib.error.URLError, OSError):  # not yet
                time.sleep(0.2)
        raise RuntimeError(f"the language model was not ready after {LONGEST} s")

    def ask(self, rules, examples, question, seed=0, freedom=0.0):
        """One answer. examples: [(question, answer)], they show what an answer has to look like.

        freedom: 0 = always the most likely word, so the same question gets the same answer. More = other words, too, and
        another seed gives another answer
        """
        messages = [{"role": "system", "content": rules}]
        for asked, answer in [*examples, (question, None)]:
            messages.append({"role": "user", "content": asked})
            if answer is not None:
                messages.append({"role": "assistant", "content": answer})
        request = urllib.request.Request(f"{self.address}/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": messages, "max_tokens": ANSWER, "temperature": freedom,
                                                          "seed": seed, "cache_prompt": True}).encode())
        try:
            with urllib.request.urlopen(request, timeout=LONGEST) as answer:
                return json.load(answer)["choices"][0]["message"]["content"].strip()
        except http.client.HTTPException as problem:
            raise RuntimeError("the program of the language model broke off in the middle of an answer") from problem

    def close(self):
        """Stop the program."""
        self.running.terminate()
        try:
            self.running.wait(10)
        except subprocess.TimeoutExpired:
            self.running.kill()
            self.running.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
