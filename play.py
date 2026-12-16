import time
import json
import urllib.request
from manager import Backend

def coach(turn):
    body = {'turn':turn}                      # словарь, как тот, что ты слал через curl
    req = urllib.request.Request('http://localhost:8000', data=json.dumps(body).encode())
    with urllib.request.urlopen(req, timeout=3.0) as r:
        answer = json.loads(r.read())
    return answer['advice']                     # достань из answer только текст совета
from concurrent.futures import ThreadPoolExecutor

class BackgroundCoach:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None                # это твой future
        

    def available(self):                   # свободен ли тренер?
        return self.current is None or self.current.done()

    def start(self, turn):                 # задать новый вопрос
        self.current = self.pool.submit(coach, turn)
        return self.current

if __name__=='__main__':
    bg = BackgroundCoach()
    backend = Backend()
    pending = None
    advice = 'нет совета'

    for turn in range(30):
        if pending is not None and pending.done():
            try:
                advice = pending.result()
                backend.record_ok()
            except Exception as e:
                print('тренер не доступен:', repr(e))
                backend.record_error()
                if backend.needs_relaunch():
                    print("пора перезапускать сервер!")
                    backend.relaunch()
        if bg.available():
            pending = bg.start(turn)
        print('ход',turn,'совет', advice)
        time.sleep(0.5)

