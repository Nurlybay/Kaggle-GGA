import json, time
from http.server import BaseHTTPRequestHandler, HTTPServer,ThreadingHTTPServer
import random


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):                      # вызывается на каждый запрос
        length = int(self.headers['Content-Length'])
        body = json.loads(self.rfile.read(length))
        print('получил:', body)
        time.sleep(random.choice([0.2] * 9 + [2.0]))                 # «модель думает»
        answer = {'advice': f"совет для хода {body['turn']}"}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(answer).encode())
ThreadingHTTPServer(('localhost', 8000), Handler).serve_forever()