"""Authenticated HTTP client for Label Studio session requests."""

from http.cookiejar import CookieJar
import json
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener
from uuid import uuid4


class Studio:
    def __init__(self, base):
        self.base = base
        self.cookies = CookieJar()
        self.client = build_opener(ProxyHandler({}), HTTPCookieProcessor(self.cookies))

    def submit_form(self, path, fields):
        self.request(path)
        self.request(path, fields, form=True)

    def upload(self, path, name, media_type, image):
        boundary = uuid4().hex
        part = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                f'Content-Type: {media_type}\r\n\r\n').encode()
        body = part + image + f"\r\n--{boundary}--\r\n".encode()
        _, raw = self.request(path, body, content_type=f"multipart/form-data; boundary={boundary}")
        return json.loads(raw)

    def request(self, path, data=None, *, form=False, method=None, content_type=None):
        headers = {"Referer": self.base + path}
        if data is not None:
            csrf = next((cookie.value for cookie in self.cookies if cookie.name == "csrftoken"), None)
            if csrf is None:
                raise RuntimeError("Label Studio did not issue a CSRF cookie")
            headers["X-CSRFToken"] = csrf
            headers["Content-Type"] = content_type or (
                "application/x-www-form-urlencoded" if form else "application/json")
            if content_type is None:
                data = (urlencode(data) if form else json.dumps(data)).encode()
        with self.client.open(Request(self.base + path, data=data, headers=headers, method=method), timeout=10) as response:
            return response.status, response.read()
