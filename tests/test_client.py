import json

from twin import client, parse
from .test_parse import MC, SLIDER

QUESTIONS = [MC, SLIDER]
OK_TEXT = json.dumps({"Q1": {"Answers": {"SelectedByPosition": 2, "SelectedText": "I favor program A"}},
                      "Q2": {"Answers": {"Values": ["40"]}}})
BAD_TEXT = json.dumps({"Q1": {"Answers": {"SelectedByPosition": 9, "SelectedText": "?"}},
                       "Q2": {"Answers": {"Values": ["40"]}}})
FIX_TEXT = json.dumps({"Q1": {"Answers": {"SelectedByPosition": 1, "SelectedText": "I strongly favor program A"}}})


class FakeSend:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, messages):
        self.calls.append(list(messages))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return client.Completion(text=item, reasoning="r", finish_reason="stop", usage={"total_tokens": 1}, latency_s=0.1)


def _jobs():
    return [client.Job(id=f"p{i}", messages=[{"role": "system", "content": "s"}, {"role": "user", "content": f"u{i}"}],
                       meta={"pid": i, "questions": QUESTIONS}) for i in (1, 2)]


def test_run_validate_repair_and_resume(tmp_path):
    out = tmp_path / "run.jsonl"
    send = FakeSend([OK_TEXT, BAD_TEXT, FIX_TEXT])
    stats = client.run_jobs(_jobs(), out, send, validator=client.ResponseValidator(), workers=1)
    assert (stats.succeeded, stats.failed, stats.repaired, stats.skipped) == (2, 0, 1, 0)
    recs = client.load_jsonl(out)
    assert recs["p1"]["ok"] and recs["p1"]["answers"]["QID158"]["SelectedByPosition"] == 2
    assert recs["p2"]["ok"] and recs["p2"]["repaired"] and recs["p2"]["answers"]["QID158"]["SelectedByPosition"] == 1
    assert recs["p2"]["answers"]["QID156"] == {"Values": ["40"]}
    assert "questions" not in recs["p2"]["meta"] and recs["p2"]["meta"]["pid"] == 2
    # the repair request carried the assistant turn and a repair message naming Q1 only
    repair_msgs = send.calls[2]
    assert repair_msgs[2]["role"] == "assistant" and repair_msgs[3]["role"] == "user"
    assert '"Q1"' in repair_msgs[3]["content"] and '"Q2"' not in repair_msgs[3]["content"]
    # resume: nothing left to do
    send2 = FakeSend([])
    stats2 = client.run_jobs(_jobs(), out, send2, validator=client.ResponseValidator(), workers=2)
    assert stats2.skipped == 2 and send2.calls == []


def test_retry_after_exception_and_failure_record(tmp_path):
    out = tmp_path / "run.jsonl"
    send = FakeSend([RuntimeError("boom"), OK_TEXT, BAD_TEXT, BAD_TEXT, BAD_TEXT, BAD_TEXT])
    stats = client.run_jobs(_jobs(), out, send, validator=client.ResponseValidator(), workers=1, max_attempts=2)
    recs = client.load_jsonl(out)
    assert recs["p1"]["ok"] and recs["p1"]["attempts"] == 2 and stats.errors == 1
    assert not recs["p2"]["ok"] and recs["p2"]["attempts"] == 2 and recs["p2"]["errors"]
    assert stats.failed == 1
    # a later successful run replaces the failed record on resume
    send2 = FakeSend([OK_TEXT])
    stats2 = client.run_jobs(_jobs(), out, send2, validator=client.ResponseValidator(), workers=1)
    assert stats2.skipped == 1 and stats2.succeeded == 1
    assert client.load_jsonl(out)["p2"]["ok"]


def test_generation_config_kwargs():
    cfg = client.GenerationConfig(model="m", enable_thinking=False, top_k=None, seed=7)
    kw = cfg.request_kwargs()
    assert kw["model"] == "m" and kw["seed"] == 7
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    cfg2 = client.GenerationConfig(model="m")
    assert cfg2.request_kwargs()["extra_body"]["top_k"] == 20
    assert cfg2.request_kwargs()["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_run_without_validator(tmp_path):
    out = tmp_path / "raw.jsonl"
    stats = client.run_jobs(_jobs(), out, FakeSend(["a", "b"]), workers=2)
    assert stats.succeeded == 2
    recs = client.load_jsonl(out)
    assert {recs["p1"]["text"], recs["p2"]["text"]} == {"a", "b"}
    assert "answers" not in recs["p1"]
    assert parse.extract_json("a") is None


class TruncSend(FakeSend):
    """Script items: "" means the thinking used up max_tokens and no answer was produced."""

    def __call__(self, messages):
        self.calls.append(list(messages))
        item = self.script.pop(0)
        return client.Completion(text=item, reasoning=f"r{len(self.calls)}", finish_reason="stop" if item else "length",
                                 usage={"completion_tokens": 100 if item else 999}, latency_s=0.1)


def test_truncated_response_is_resampled_not_repaired(tmp_path):
    send = TruncSend(["", OK_TEXT, OK_TEXT])
    stats = client.run_jobs(_jobs(), tmp_path / "a.jsonl", send, validator=client.ResponseValidator(), workers=1)
    rec = client.load_jsonl(tmp_path / "a.jsonl")["p1"]
    assert (stats.succeeded, stats.failed, stats.repaired) == (2, 0, 0)
    assert rec["ok"] and rec["n_truncated"] == 1 and rec["attempt_tokens"] == [999, 100] and rec["finish_reason"] == "stop"
    assert send.calls[1] == send.calls[0]                    # same prompt again, no repair turn
    # the cut-off response is kept, the answer is the retry's, and an untouched record has none
    assert rec["cut_off"] == [{"call": "attempt", "attempt": 1, "completion_tokens": 999, "text": "", "reasoning": "r1"}]
    assert rec["reasoning"] == "r2" and client.cut_off_responses(rec) == rec["cut_off"]
    other = client.load_jsonl(tmp_path / "a.jsonl")["p2"]
    assert other["cut_off"] == [] and client.cut_off_responses(other) == []
    # truncated twice: the repair turn is the last resort
    send = TruncSend(["", "", OK_TEXT, OK_TEXT])
    client.run_jobs(_jobs(), tmp_path / "b.jsonl", send, validator=client.ResponseValidator(), workers=1)
    rec = client.load_jsonl(tmp_path / "b.jsonl")["p1"]
    assert rec["ok"] and rec["repaired"] and rec["n_truncated"] == 2 and len(send.calls[2]) == 4
    assert [(c["attempt"], c["reasoning"]) for c in client.cut_off_responses(rec)] == [(1, "r1"), (2, "r2")]
    # the repair turn is cut off too: all three responses are kept, none twice
    send = TruncSend(["", "", "", OK_TEXT])
    client.run_jobs(_jobs(), tmp_path / "c.jsonl", send, validator=client.ResponseValidator(), workers=1)
    rec = client.load_jsonl(tmp_path / "c.jsonl")["p1"]
    assert not rec["ok"] and [(c["call"], c["attempt"], c["reasoning"]) for c in client.cut_off_responses(rec)] == [
        ("attempt", 1, "r1"), ("attempt", 2, "r2"), ("repair", 2, "r3")]
    # records written before cut_off existed still work
    del rec["cut_off"], rec["answered_attempt"]
    assert [c["reasoning"] for c in client.cut_off_responses(rec)] == ["r2"]


def test_cut_off_survives_a_failed_retry(tmp_path):
    class Send(TruncSend):
        def __call__(self, messages):
            if len(self.calls) == 1:
                self.calls.append(list(messages))
                raise RuntimeError("server died")
            return super().__call__(messages)
    send = Send(["", OK_TEXT])
    client.run_jobs(_jobs()[:1], tmp_path / "a.jsonl", send, validator=client.ResponseValidator(), workers=1)
    rec = client.load_jsonl(tmp_path / "a.jsonl")["p1"]
    assert not rec["ok"] and [c["reasoning"] for c in client.cut_off_responses(rec)] == ["r1"]
