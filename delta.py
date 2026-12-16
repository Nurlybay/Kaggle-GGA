import numpy as np

a = np.zeros((100, 100))           # чёрный экран
b = a.copy()
b[10:20, 10:20] = 1.0              # появился маленький враг
c = np.ones((100, 100))            # экран стал белым: смена сцены

a_a = float(np.abs(a - a).mean())
a_b = float(np.abs(a - b).mean())
a_c = float(np.abs(a - c).mean())
print("a_a",a_a,"a_b",a_b,"a_c",a_c)