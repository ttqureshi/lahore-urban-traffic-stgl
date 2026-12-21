"""run_queue (used by the training notebooks): skip finished runs, keep going after a failure, time guard."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import run_queue as rq  # noqa: E402

WRITE = ("import os, sys, json, time; time.sleep(float(sys.argv[2])); d = sys.argv[1]; os.makedirs(d, exist_ok=True); "
         "json.dump({}, open(os.path.join(d, 'metrics.json'), 'w')); print('done', d)")


def job(res, name, gpu, sleep=0.0, minutes=1, fail=False):
    code = "import sys; sys.exit(3)" if fail else WRITE
    return dict(name=name, gpu=gpu, minutes=minutes, cmd=[sys.executable, "-c", code, os.path.join(res, name), sleep])


def test_queues_skip_fail_and_deadline(tmp_path):
    res = str(tmp_path / "res")
    runs = [job(res, "a", 0), job(res, "bad", 0, fail=True), job(res, "b", 0),
            job(res, "c", 1), job(res, "cpu1", None), job(res, "toolong", 1, minutes=10 ** 6)]
    st = rq.run_queues(runs, res, str(tmp_path), deadline=time.time() + 600, poll_s=1)
    assert st["a"]["status"] == "ok" and st["b"]["status"] == "ok" and st["c"]["status"] == "ok"
    assert st["cpu1"]["status"] == "ok" and st["cpu1"]["queue"] == "cpu"
    assert st["bad"]["status"].startswith("FAILED")
    assert st["toolong"]["status"].startswith("not started")
    assert "done" in open(os.path.join(res, "a", "stdout.txt")).read()
    # second pass: everything finished is skipped
    st2 = rq.run_queues(runs[:1], res, str(tmp_path), deadline=time.time() + 600, poll_s=1)
    assert st2["a"]["status"].startswith("skipped")
    assert json.load(open(os.path.join(res, "queue_status.json")))["bad"]["status"].startswith("FAILED")


def test_hard_deadline_stops_a_running_job(tmp_path):
    res = str(tmp_path / "res")
    t0 = time.time()
    st = rq.run_queues([job(res, "slow", 0, sleep=120)], res, str(tmp_path), deadline=t0 + 600,
                       hard_deadline=t0 + 3, poll_s=1)
    assert st["slow"]["status"].startswith("killed") and time.time() - t0 < 90


def test_pack_and_copy(tmp_path):
    res = tmp_path / "results"
    (res / "r1").mkdir(parents=True)
    (res / "r1" / "metrics.json").write_text("{}")
    (res / "r1" / "ckpt_last.pt").write_bytes(b"x")
    z = rq.pack_results(str(res), str(tmp_path / "r.zip"))
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert any(n.endswith("r1/metrics.json") for n in names) and not any("ckpt_last" in n for n in names)
    assert rq.copy_runs(str(res), str(tmp_path / "copy")) == 2
    assert rq.copy_runs(str(res), str(tmp_path / "copy")) == 0
