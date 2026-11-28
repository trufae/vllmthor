"""Record which revision and user constraint reach Pocket Mai's provider in a resumed chat."""

from contextlib import contextmanager
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from check_pmai_tool_budget import Replay


def completed_discovery(messages):
    latest = max(i for i, m in enumerate(messages) if m["role"] == "user")
    recent = messages[latest+1:]
    replies = {m["tool_call_id"] for m in recent if m["role"] == "tool"}
    for m in recent:
        for call in m.get("tool_calls") or []:
            if call.get("id") not in replies:
                continue
            fn = call["function"]
            if fn["name"] == "list_tools":
                return True
            if fn["name"] == "call_tool":
                try:
                    arguments = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                except ValueError:
                    continue
                if isinstance(arguments, dict) and arguments.get("name") in ("list-tools", "list_tools"):
                    return True
    return False


class Provider(Replay):
    def send_payload(self, content, mime="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def forward(self, body=None):
        path = self.path.removeprefix("/v1")
        request = Request(self.server.upstream.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=240)
        except HTTPError as error:
            response = error
        with response:
            self.send_response(response.status)
            self.send_header("Content-Type", response.headers["Content-Type"])
            self.end_headers()
            for line in response:
                self.wfile.write(line)
                self.wfile.flush()

    def do_GET(self):
        if self.server.upstream and not self.server.preparing:
            return self.forward()
        self.send_payload(json.dumps({"data": [{"id": self.server.model, "max_model_len": 262144}]}).encode())

    def do_POST(self):
        if self.server.preparing:
            return super().do_POST()
        body = self.rfile.read(int(self.headers["Content-Length"]))
        payload = json.loads(body)
        conversation = payload["messages"]
        text = "\n".join(m["content"] if isinstance(m.get("content"), str) else
                         "".join(p.get("text", "") for p in m.get("content") or [] if isinstance(p, dict))
                         for m in conversation)
        summary = "Transcript (chronological, with roles and tool call IDs)" in text
        case, tag = self.server.case, self.server.tag
        incoming = [t["function"]["name"] for t in payload.get("tools") or []]
        menu = self.server.session_menu
        if incoming and not summary and menu != "full":
            if set(incoming) != {"files_read_range", "list_tools", "call_tool"}:
                raise ValueError("Expected one direct file read and two discovery wrappers")
            if menu == "direct" or completed_discovery(conversation):
                payload["tools"] = [t for t in payload["tools"] if t["function"]["name"] == "files_read_range"]
                body = json.dumps(payload, ensure_ascii=False).encode()
        if incoming and not summary and self.server.constrain_tools:
            payload["constrain_auto_tools"] = True
            body = json.dumps(payload, ensure_ascii=False).encode()
        versions = ("link_with: libsdb.get_static_lib()", "link_with: libsdb_static_link") if case == "sdb" else (
            'GIT_FLAGS="--depth=${WRAP_depth}"', 'GIT_FLAGS="--depth=${WRAP_depth} "')
        self.server.observed.append(dict(summary_prompt=summary, short_brief="Write a working brief in at most 100 words." in text,
            literal_brief="Keep user-supplied output field names verbatim." in text,
            messages=len(conversation), body_bytes=len(body),
            messages_sha256=sha256(json.dumps(conversation, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            contains_scope=tag in text, prior_source=versions[0] in text, updated_source=versions[1] in text,
            tools=[t["function"]["name"] for t in payload.get("tools") or []]))
        if menu != "full":
            self.server.observed[-1]["client_tools"] = incoming
            self.server.observed[-1]["sent_body_sha256"] = sha256(body).hexdigest()
        if self.server.upstream:
            self.forward(body)
            return
        # Deliberately omit the scope from the synthetic brief. The captures can
        # then show whether a mode forwards the user's original constraint too.
        message = dict(role="assistant", content="Earlier source reads were reviewed.")
        finish = "stop"
        if summary and self.server.cutoffs_remaining:
            self.server.cutoffs_remaining -= 1
            message["content"] = "Partial working brief"
            finish = "length"
        elif not summary:
            latest = max(i for i, m in enumerate(conversation) if m["role"] == "user")
            done = sum(m["role"] == "tool" for m in conversation[latest+1:])
            reads = sum(m.get("tool_call_id", "").startswith("current-read-") for m in conversation[latest+1:])
            if self.server.probe_discovery and not done and "list_tools" in self.server.observed[-1]["tools"]:
                call = dict(index=0, id="current-discovery", type="function", function=dict(name="list_tools", arguments="{}"))
                message = dict(role="assistant", tool_calls=[call])
                finish = "tool_calls"
            elif reads < len(self.server.reads) and payload.get("tools"):
                path, start, end = self.server.reads[reads]
                fn = dict(name="files_read_range", arguments=json.dumps(dict(path=path, start_line=start, end_line=end)))
                call = dict(index=0, id=f"current-read-{reads}", type="function", function=fn)
                message = dict(role="assistant", tool_calls=[call])
                finish = "tool_calls"
            else:
                message["content"] = "Request capture finished."
        header = dict(id="chatcmpl-session-probe", model=self.server.model, created=1)
        usage = dict(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        if payload.get("stream"):
            events = [dict(choices=[dict(index=0, delta=message, finish_reason=None)]),
                      dict(choices=[dict(index=0, delta={}, finish_reason=finish)]), dict(choices=[], usage=usage)]
            stream = "".join("data: "+json.dumps(dict(header, object="chat.completion.chunk", **event))+"\n\n" for event in events)
            self.send_payload((stream+"data: [DONE]\n\n").encode(), "text/event-stream")
        else:
            self.send_payload(json.dumps(dict(header, object="chat.completion", usage=usage,
                choices=[dict(index=0, message=message, finish_reason=finish)])).encode())


@contextmanager
def observed_provider(args, case):
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        server.preparing = True
        server.cutoffs_remaining = 2 if args.start_with_two_cutoffs else 0
        server.upstream = None if args.capture_only else args.url
        server.model, server.case, server.tag = args.model, args.case, case["tag"]
        server.session_menu, server.probe_discovery = args.session_menu, args.probe_discovery
        server.constrain_tools = args.constrain_session_tools
        server.reads, server.observed = case["reads"][0], []
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
