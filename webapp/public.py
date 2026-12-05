"""Prediction-only web entry point for the Azure classroom demo."""

from http.server import ThreadingHTTPServer
import logging
import os
from urllib.parse import urlsplit

from .server import Handler, ASSETS, render_page
from .prediction.models import model_status


class PublicHandler(Handler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            page = render_page("/").decode("utf-8")
            page = page.replace("</title>", "</title><style>#choose-model{display:none}"
                                '.sidebar nav a:not([href="/"]){display:none}</style>')
            self.reply(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/model":
            self.reply_json(200, model_status(self.server))
        elif path == "/healthz":
            self.reply_json(200, {"status": "ok"})
        elif path in ASSETS and path in {"/assets/styles.css", "/assets/blocks.js"}:
            super().do_GET()
        else:
            self.reply_json(404, {"error": "Unknown route."})

    def do_POST(self):
        if self.path == "/predict":
            super().do_POST()
        else:
            self.reply_json(404, {"error": "Unknown route."})


def main():
    if not os.getenv("EKYC_SCORING_URL") or not os.getenv("EKYC_SCORING_KEY"):
        raise SystemExit("Configure the Azure ML endpoint URL and key.")
    logging.basicConfig(level=logging.INFO)
    with ThreadingHTTPServer(("0.0.0.0", 8081), PublicHandler) as server:
        server.local_score = None
        server.active_model = {"source": "endpoint", "name": "Azure ML · quality-staging",
                               "quality": True}
        server.model_error = ""
        server.review_queue = None
        server.review_intake = None
        server.live_review = None
        server.serve_forever()


if __name__ == "__main__":
    main()
