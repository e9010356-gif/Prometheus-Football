"""Not a language model. It only answers as the program of llama.cpp does, for the tests of language_model.py.

It is loaded at the second question whether it is ready, and a slow one never. Its answer tells what it was asked: all
messages, and how freely. One that falls asleep stops in the middle of it.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

settings = dict(zip(sys.argv[1::1], sys.argv[2::1]))
if "broken" in settings["--model"]:
    sys.exit(3)


class Answers(BaseHTTPRequestHandler):
    asked = 0

    def send(self, code, what, missing=0):
        body = json.dumps(what).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body) + missing))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        Answers.asked += 1
        self.send(200 if Answers.asked > 1 and "slow" not in settings["--model"] else 503, {"status": "ok"})

    def do_POST(self):
        question = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        said = " / ".join(f"{one['role']}: {one['content']}" for one in question["messages"])
        text = f"  {self.path} {said} / seed {question['seed']}, freedom {question['temperature']}\n"
        asleep = "asleep" in settings["--model"]
        self.send(200, {"choices": [{"message": {"role": "assistant", "content": text}}]}, missing=9 if asleep else 0)

    def log_message(self, *_):
        pass


HTTPServer((settings["--host"], int(settings["--port"])), Answers).serve_forever()
