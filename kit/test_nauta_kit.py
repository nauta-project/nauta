import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "kit" / "nauta_kit.py"


def load_kit():
    import importlib.util
    spec = importlib.util.spec_from_file_location("nauta_kit", KIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ValidateExtraTests(unittest.TestCase):
    def setUp(self):
        self.kit = load_kit()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = self.tmp.name
        self.server_dir = os.path.join(self.cwd, "bin")
        self.model_dir = os.path.join(self.cwd, "models")
        os.makedirs(self.server_dir)
        os.makedirs(self.model_dir)
        self.server = os.path.join(self.server_dir, "llama-server")
        self.model = os.path.join(self.model_dir, "m.gguf")
        for p in (self.server, self.model):
            Path(p).write_text("x")
        self.allowed = [self.server_dir, self.model_dir]

    def test_allows_normal_flags(self):
        tokens = self.kit.validate_extra("-ngl 99 --threads 8", self.allowed)
        self.assertEqual(tokens, ["-ngl", "99", "--threads", "8"])

    def test_allows_host_localhost(self):
        for host in ("127.0.0.1", "localhost"):
            self.kit.validate_extra("--host %s" % host, self.allowed)
            self.kit.validate_extra("--host=%s" % host, self.allowed)

    def test_rejects_host_non_local(self):
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--host 0.0.0.0", self.allowed)
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--host=example.com", self.allowed)

    def test_rejects_api_key(self):
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--api-key secret", self.allowed)
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--api-key=secret", self.allowed)

    def test_rejects_lora(self):
        lora = os.path.join(self.model_dir, "a.gguf")
        Path(lora).write_text("x")
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--lora %s" % lora, self.allowed)

    def test_rejects_slot_save_path(self):
        p = os.path.join(self.cwd, "slots")
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--slot-save-path %s" % p, self.allowed)

    def test_rejects_log_file(self):
        p = os.path.join(self.cwd, "server.log")
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--log-file %s" % p, self.allowed)

    def test_rejects_path_outside_allowed_folders(self):
        outside = os.path.join(self.tmp.name, "outside", "x.gguf")
        os.makedirs(os.path.dirname(outside), exist_ok=True)
        Path(outside).write_text("x")
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--model %s" % outside, self.allowed)

    def test_allows_path_inside_allowed_folder(self):
        inside = os.path.join(self.model_dir, "mmproj.gguf")
        Path(inside).write_text("x")
        tokens = self.kit.validate_extra("--mmproj %s" % inside, self.allowed)
        self.assertIn(inside, tokens)

    def test_rejects_path_traversal_outside(self):
        escape = os.path.join(self.model_dir, "..", "..", "etc", "passwd")
        with self.assertRaises(ValueError):
            self.kit.validate_extra("--some %s" % escape, self.allowed)


class ValidateOutPathTests(unittest.TestCase):
    def setUp(self):
        self.kit = load_kit()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = self.tmp.name

    def test_allows_path_inside_cwd(self):
        out = os.path.join(self.cwd, "nauta_result.json")
        self.assertEqual(self.kit.validate_out_path(out, self.cwd), os.path.realpath(out))

    def test_allows_relative_inside_cwd(self):
        old = os.getcwd()
        os.chdir(self.cwd)
        try:
            self.assertEqual(self.kit.validate_out_path("nauta_result.json", self.cwd), os.path.realpath("nauta_result.json"))
        finally:
            os.chdir(old)

    def test_rejects_path_outside_cwd(self):
        outside = os.path.join(self.tmp.name, "..", "escape.json")
        with self.assertRaises(ValueError):
            self.kit.validate_out_path(outside, self.cwd)

    def test_rejects_absolute_outside_cwd(self):
        with self.assertRaises(ValueError):
            self.kit.validate_out_path("/tmp/escape.json", self.cwd)


class NormalRunTests(unittest.TestCase):
    def test_normal_run_prints_sha_and_command(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cwd = tmp.name
        server = Path(cwd) / "llama-server"
        model = Path(cwd) / "model.gguf"
        model.write_bytes(b"GGUF-fake-model")
        server.write_text("""#!/usr/bin/env python3
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = 8097
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == '--port' and i + 1 < len(args):
        port = int(args[i+1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        self.rfile.read(n)
        body = json.dumps({'timings': {'prompt_per_second': 100.0, 'predicted_per_second': 50.0, 'prompt_n': 10}}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        body = json.dumps({'status': 'ok'}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
HTTPServer(('127.0.0.1', port), H).serve_forever()
""")
        server.chmod(server.stat().st_mode | stat.S_IEXEC)
        out = Path(cwd) / "out.json"
        # pick a free port
        import socket
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        cmd = [sys.executable, str(KIT), "--server", str(server), "--model", str(model),
               "--out", str(out), "--yes", "--skip-model-hash", "--port", str(port),
               "--ctx", "512", "--depths", "0", "--load-timeout", "30"]
        env = os.environ.copy()
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("Kit SHA-256:", proc.stdout)
        self.assertIn("command:", proc.stdout)
        self.assertIn(str(server), proc.stdout)
        self.assertIn("--host 127.0.0.1", proc.stdout)
        self.assertTrue(out.exists())
        data = json.loads(out.read_text())
        self.assertEqual(data["kit"]["version"], "0.2")
        self.assertTrue(data["kit"]["sha256"])
        self.assertEqual(len(data["runs"]), 4)


if __name__ == "__main__":
    unittest.main()
