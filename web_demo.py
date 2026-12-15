"""Standalone localhost UI for the Final OpenCLIP project."""
import argparse
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from PIL import Image
from test import Test

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD = 8 * 1024 * 1024


class DemoHandler(BaseHTTPRequestHandler):
    def send_data(self, content, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, value, status=200):
        self.send_data(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        if self.path == "/":
            self.send_data((ROOT / "web/index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/gallery":
            self.send_json([{"image": "/image/" + row["article_id"], "title": row["headline"]}
                            for row in self.server.lab.gallery])
        elif self.path in self.server.photo_paths:
            self.send_data(self.server.photo_paths[self.path].read_bytes(), "image/jpeg")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        mime = self.headers.get_content_type()
        if (self.path, mime) not in {("/search/text", "text/plain"), ("/search/image", "application/octet-stream")}:
            self.send_json({"error": "请求格式不正确。"}, 400)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = 4000 if self.path == "/search/text" else MAX_UPLOAD
            if not 0 < size <= limit:
                raise ValueError("文字或图片为空，或超过大小限制。")
            body = self.rfile.read(size)
            if self.path == "/search/text":
                query = body.decode("utf-8").strip()
                if not query:
                    raise ValueError("请输入文字。")
                with self.server.model_lock:
                    result = self.server.lab.text_to_image(query)[0]
            else:
                stream = io.BytesIO(body)
                try:
                    with Image.open(stream) as photo:
                        w, h = photo.size
                        if photo.format not in {"PNG", "JPEG", "WEBP"}:
                            raise ValueError("请选择 JPEG、PNG 或 WebP 图片。")
                        if w*h > 20_000_000 or max(w, h) > min(w, h)*40:
                            raise ValueError("图片尺寸过大或过于狭长，请先缩小或裁剪。")
                        photo.load()
                except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
                    raise ValueError("无法读取这张图片，请重新选择。") from exc
                stream.seek(0)
                with self.server.model_lock:
                    result = self.server.lab.image_to_text(stream)[0]
            self.send_json({"image": "/image/" + result["article_id"], "caption": result["caption"],
                            "headline": result["headline"], "score": result["score"]})
        except (ValueError, UnicodeError) as exc:
            self.send_json({"error": str(exc)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        print("正在加载 OpenCLIP 并计算候选库向量……", flush=True)
        server.lab = Test()
        server.model_lock = Lock()
        server.photo_paths = {"/image/" + row["article_id"]: server.lab.image_root / row["image"]
                              for row in server.lab.gallery}
        print(f"浏览器打开 http://127.0.0.1:{server.server_port}/ ，按 Ctrl+C 停止。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
