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
from patch_view import patch_views, png_url

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD = 8 * 1024 * 1024
TOP_K = 3


def search_payload(lab, matches, source):
    """按文章 ID 关联图库下标，打包排名、切块对照图和兼容旧接口的首位结果。"""
    indices = {row["article_id"]: i for i, row in enumerate(lab.gallery)}
    results = [
        dict(index=indices[r["article_id"]], image="/image/" + r["article_id"],
             caption=r["caption"], headline=r["headline"], score=r["score"])
        for r in matches
    ]
    correct, wrong = patch_views(lab.model.image_encoder, source)
    # Keep the first match at the top level for existing clients.
    return dict(**results[0], results=results,
                patches=dict(correct=png_url(correct), wrong=png_url(wrong)))


class DemoHandler(BaseHTTPRequestHandler):
    def send_data(self, content, mime, status=200):
        """写入状态码、内容类型和字节长度，再发送响应正文。"""
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, value, status=200):
        """将结果序列化为 UTF-8 编码的 JSON 并发送给浏览器。"""
        self.send_data(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        """按请求路径返回网页资源、候选图库或指定的新闻图片。"""
        if self.path in ("/", "/app.js", "/style.css"):
            name = "index.html" if self.path == "/" else self.path[1:]
            mime = {"index.html": "text/html", "app.js": "text/javascript", "style.css": "text/css"}
            self.send_data((ROOT / "web" / name).read_bytes(), mime[name] + "; charset=utf-8")
        elif self.path == "/gallery":
            self.send_json([{"image": "/image/" + row["article_id"], "title": row["headline"]}
                            for row in self.server.lab.gallery])
        elif self.path in self.server.photo_paths:
            self.send_data(self.server.photo_paths[self.path].read_bytes(), "image/jpeg")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        """校验文本或图片请求，返回检索前三名和切块对照图，输入无效时返回 400。"""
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
                    matches = self.server.lab.text_to_image(query, top_k=TOP_K)
                source = matches[0]["image"]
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
                    matches = self.server.lab.image_to_text(stream, top_k=TOP_K)
                source = io.BytesIO(body)
            self.send_json(search_payload(self.server.lab, matches, source))
        except (ValueError, UnicodeError) as exc:
            self.send_json({"error": str(exc)}, 400)


def main():
    """在本机启动网页服务，供各次查询复用同一个模型和候选库。"""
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
