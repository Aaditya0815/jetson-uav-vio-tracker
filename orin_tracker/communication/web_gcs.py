import json
import logging
import threading
import time
import socketserver
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable, Optional

# Python 3.6 (JetPack 4.6.x) lacked ThreadingHTTPServer.
# The Orin runs Python 3.10+ but we keep this ThreadingMixIn fallback for
# compatibility with both boards from one codebase.
class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True

import cv2
import numpy as np

logger = logging.getLogger("communication.web_gcs")

# HTML Dashboard with JavaScript to handle clicks and scale coordinates
INDEX_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Orin Target Tracker GCS</title>
    <style>
        body {
            background-color: #121212;
            color: #ffffff;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            text-align: center;
            margin: 0;
            padding: 20px;
        }
        h1 { margin-bottom: 5px; }
        p { color: #aaaaaa; margin-bottom: 20px; }
        #video-container {
            display: inline-block;
            border: 2px solid #333;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 4px 15px rgba(0,0,0,0.5);
            cursor: crosshair;
        }
        img {
            display: block;
            /* We let the browser scale the image natively */
            max-width: 100%;
            height: auto;
        }
    </style>
</head>
<body>
    <h1>Orin Tracker GCS</h1>
    <p>Click on any bounding box to lock target. Click elsewhere to deselect.</p>
    
    <div id="video-container">
        <img id="video-feed" src="/video_feed" alt="Live Video Feed" />
    </div>
    <div id="status" style="margin-top: 10px; color: #00ffcc; font-weight: bold;">Status: Ready</div>

    <script>
        const img = document.getElementById('video-feed');
        const status = document.getElementById('status');
        
        img.addEventListener('click', function(event) {
            // Calculate relative click coordinates [0.0 to 1.0]
            const rect = img.getBoundingClientRect();
            const relX = (event.clientX - rect.left) / rect.width;
            const relY = (event.clientY - rect.top) / rect.height;
            
            status.innerText = `Clicking at (${(relX * 100).toFixed(1)}%, ${(relY * 100).toFixed(1)}%)...`;
            
            // Send to Orin
            fetch('/click', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ x_rel: relX, y_rel: relY })
            }).then(response => {
                if (response.ok) {
                    status.innerText = `Target command sent (${(relX * 100).toFixed(1)}%, ${(relY * 100).toFixed(1)}%)`;
                } else {
                    status.innerText = "Error sending click command.";
                }
            }).catch(err => {
                status.innerText = "Network error sending click: " + err;
            });
        });
    </script>
</body>
</html>
"""

class WebGCS:
    """
    Ultra-low latency MJPEG Web Server for Ground Control Station (GCS).
    Runs in a background thread to serve video and receive user clicks.
    """
    def __init__(self, port: int = 5000, on_click_callback: Optional[Callable[[float, float], None]] = None):
        self.port = port
        self.on_click_callback = on_click_callback
        
        self._latest_frame = None   # raw BGR ndarray (encoded in HTTP thread)
        self._frame_condition = threading.Condition()
        self._server = None   # type: Optional[ThreadingHTTPServer]
        self._thread = None   # type: Optional[threading.Thread]

    def start(self) -> None:
        """Starts the background HTTP server thread."""
        handler_class = self._make_handler_class()
        
        try:
            self._server = ThreadingHTTPServer(('0.0.0.0', self.port), handler_class)
            logger.info("Web GCS started. Open http://<orin-ip>:%d in a browser.", self.port)
        except OSError as e:
            logger.error("Failed to start Web GCS on port %d: %s", self.port, e)
            return

        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def push_frame(self, frame: np.ndarray) -> None:
        """
        Store the latest display frame for the streaming thread to encode.

        IMPORTANT: JPEG encoding was moved OUT of this method and into the
        HTTP handler thread. Previously this method spent ~3-5ms on
        cv2.imencode(), blocking the GPU inference pipeline. Now it just
        stores a reference (~0ms), and the HTTP thread encodes on its own
        time. Net effect: inference starts 3-5ms sooner each frame.
        """
        with self._frame_condition:
            self._latest_frame = frame
            self._frame_condition.notify_all()

    def stop(self) -> None:
        """Shuts down the server cleanly."""
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        if self._thread:
            self._thread.join(timeout=1.0)
        logger.info("Web GCS stopped.")

    def _make_handler_class(self):
        # We define the handler inside a method so it can close over `self`
        parent = self

        class GCSHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/':
                    self.send_response(200)
                    self.send_header('Content-type', 'text/html')
                    self.end_headers()
                    self.wfile.write(INDEX_HTML.encode('utf-8'))
                    
                elif self.path == '/video_feed':
                    self.send_response(200)
                    self.send_header('Age', '0')
                    self.send_header('Cache-Control', 'no-cache, private')
                    self.send_header('Pragma', 'no-cache')
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
                    self.end_headers()
                    
                    try:
                        while True:
                            with parent._frame_condition:
                                # Wait for a new frame to be pushed
                                parent._frame_condition.wait(timeout=1.0)
                                raw_frame = parent._latest_frame
                            
                            if raw_frame is None:
                                continue

                            # Encode to JPEG in THIS thread (not the main loop).
                            # This frees ~3-5ms of CPU from the inference pipeline.
                            ret, jpeg = cv2.imencode(
                                '.jpg', raw_frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 70]
                            )
                            if not ret:
                                continue
                            jpeg_bytes = jpeg.tobytes()

                            # Write the MJPEG boundary and frame directly to wfile
                            self.wfile.write(b'--FRAME\r\n')
                            self.wfile.write(b'Content-Type: image/jpeg\r\n')
                            self.wfile.write(f'Content-Length: {len(jpeg_bytes)}\r\n\r\n'.encode('utf-8'))
                            self.wfile.write(jpeg_bytes)
                            self.wfile.write(b'\r\n')
                    except Exception as e:
                        # Client disconnected (e.g. closed browser)
                        pass
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == '/click':
                    content_length = int(self.headers.get('Content-Length', 0))
                    post_data = self.rfile.read(content_length)
                    
                    try:
                        data = json.loads(post_data.decode('utf-8'))
                        rel_x = float(data.get("x_rel", 0.0))
                        rel_y = float(data.get("y_rel", 0.0))
                        
                        if parent.on_click_callback:
                            # Fire callback in the server thread. Main loop will pick up state changes.
                            parent.on_click_callback(rel_x, rel_y)
                            
                        self.send_response(200)
                    except Exception as e:
                        logger.error("Failed to parse click command: %s", e)
                        self.send_response(400)
                    
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                # Suppress default HTTP logging to keep the terminal clean
                pass

        return GCSHandler
