# 1. Сделай случайную картинку 1024x1024 (np.random.randint(0, 256, (1024,1024,3), dtype=np.uint8)
#    -> Image.fromarray(...)).
# 2. Напиши функцию data_url_size(im, quality), которая сохраняет im в JPEG в io.BytesIO,
#    кодирует в base64 и возвращает (len(строки), время_кодирования_в_мс).
# 3. Вызови её для сторон 1024, 512, 256 и качества 90 и 50. Выведи таблицу.

import numpy as np
from PIL import Image
import io
import base64
import time
im = Image.fromarray(np.random.randint(0,256,(1024,1024,3),dtype=np.uint8))
def data_url_size(im,quality):
    buf = io.BytesIO()
    t0 = time.perf_counter()
    im.save(buf,format = 'JPEG', quality = quality)
    raw = buf.getvalue()
    s = base64.b64encode(raw).decode()
    ms = (time.perf_counter() - t0)*1000
    return (len(s),ms)

for side in (1024,512,256):
    for q in (90,50):
        times = []
        small = im.resize((side,side))
        data_url_size(small, q)
        for _ in range(20):
            size,ms = data_url_size(small,q)
            times.append(ms)
        median = sorted(times)[len(times)//2]
        print(side,q,size,median)