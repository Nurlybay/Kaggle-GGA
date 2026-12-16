import time
from statistics import mean, median
import json
import urllib.request
from play import coach
# сюда скопируй импорты json, urllib и функцию coach

times = []
failed = 0
for turn in range(100):
    start = time.perf_counter()
    try:
        coach(turn)
        times.append(time.perf_counter()-start)
        print(turn, round(times[-1], 2))
    except Exception as e:
        failed+=1
        print(repr(e))
    
print('failed', failed, 'из 100')
print('mean',mean(times),'median',median(times),'max',max(times),'95%',sorted(times)[int(len(times)*0.95)])
# напечатай: среднее, медиану, 95-й перцентиль, максимум