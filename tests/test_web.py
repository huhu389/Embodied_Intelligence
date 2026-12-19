"""Check public routes, assets and storage isolation without a browser."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from urllib.parse import urljoin

from shifang.web import create_app


class WebTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.client = create_app(self.root).test_client()

    def get(self, path):
        with self.client.get(path) as response:
            self.assertEqual(response.status_code, 200, path)
            return response.get_data(as_text=True)

    def test_landing_and_old_training_links(self):
        self.assertEqual(self.get("/"), self.get("/dual"))
        for link in ("/?model=local", "/?push=local"):
            self.assertEqual(self.get(link), self.get("/probe"))

    def test_pages_and_imports(self):
        seen = set()

        def load(path):
            if path in seen:
                return
            seen.add(path)
            content = self.get(path)
            for ref in re.findall(
                r"""(?:src=|href=|from\s+)["']([./][^'"]+)["']""", content
            ):
                load(urljoin(path, ref))

        for path in (
            "/dual",
            "/push",
            "/training",
            "/probe",
            "/learning",
            "/assistant",
        ):
            load(path)
        self.assertIn("/static/vendor/three.js", seen)
        self.assertIn("/static/dual/intent.js", seen)

    def test_dual_does_not_initialize_unused_sessions(self):
        response = self.client.post(
            "/dual", json={"op": "state"}, headers={"X-Lab": "1"}
        )
        self.assertEqual(response.json["mode"], "ready")
        self.assertIn("记号笔", response.json["items"])
        self.assertFalse((self.root / "human").exists())

    def test_shared_command_guard(self):
        for path in ("/dual", "/push", "/train", "/probe", "/api", "/service"):
            self.assertEqual(self.client.post(path, json={}).status_code, 403)
            response = self.client.post(path, json=[], headers={"X-Lab": "1"})
            self.assertEqual(response.status_code, 400)
