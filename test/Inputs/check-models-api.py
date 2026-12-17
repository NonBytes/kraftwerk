#!/usr/bin/env python3
"""Helper for test/Service/models-api.test."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

server_bin, binary_path, oss_db, tmp_home = sys.argv[1:5]

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()

env = os.environ.copy()
env["KRAFTWERK_OFFLINE"] = "1"
env["KRAFTWERK_OSS_INDEX"] = oss_db
env["HOME"] = tmp_home
os.makedirs(tmp_home, exist_ok=True)

proc = subprocess.Popen(
    [server_bin, binary_path, f"--port={port}", "--host=127.0.0.1"],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
try:
    base = f"http://127.0.0.1:{port}"
    st = None
    for _ in range(80):
        try:
            with urllib.request.urlopen(base + "/api/models/status", timeout=2) as r:
                st = json.loads(r.read().decode())
                break
        except Exception:
            time.sleep(0.1)
    if st is None:
        raise RuntimeError("kraftwerk-server did not start in time")

    assert st["offline"] is True, st
    assert len(st["presets"]) >= 3, st["presets"]
    assert st["ossIndex"]["exists"] is True and st["ossIndex"]["projects"] == 1, st["ossIndex"]
    print(f"STATUS OK: {st['ossIndex']['projects']} proj, {st['ossIndex']['signatures']} sigs")

    req = urllib.request.Request(
        base + "/api/models/download",
        data=json.dumps({"preset": "oss-embed-v1"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(req, timeout=5)
        raise AssertionError("expected KRAFTWERK_OFFLINE rejection")
    except urllib.error.HTTPError as e:
        assert e.code == 400
        print("OFFLINE BLOCK OK:", e.read().decode().strip())

    req2 = urllib.request.Request(
        base + "/api/oss/identify",
        data=json.dumps({"index_path": oss_db, "use_embeddings": False, "apply_names": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req2, timeout=30) as r2:
        rep = json.loads(r2.read().decode())
    assert rep["libraries"][0]["project"] == "minilib", rep
    assert rep["libraries"][0]["version_range"] == "1.4.1", rep
    assert rep["renamed"] >= 1, rep
    print(f"OSS API OK: {rep['libraries'][0]['project']} {rep['libraries'][0]['version_range']} renamed: {rep['renamed']}")

    # Verify /api/fs/list resolves file paths to their parent directory and filters extensions.
    q = urllib.parse.urlencode({"path": oss_db, "ext": ".db"})
    with urllib.request.urlopen(base + "/api/fs/list?" + q, timeout=10) as r3:
        fs_res = json.loads(r3.read().decode())
    names = [e["name"] for e in fs_res["entries"] if not e["isDir"]]
    assert os.path.basename(oss_db) in names, fs_res
    print(f"FS LIST OK: {len(names)} matching files")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
