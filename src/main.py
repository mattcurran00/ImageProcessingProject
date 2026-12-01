import cv2
import numpy as np
from matplotlib import pyplot as plt

scene = cv2.imread('waldo.jpg')
waldo = cv2.imread('template.png')

scene_gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
waldo_gray = cv2.cvtColor(waldo, cv2.COLOR_BGR2GRAY)

THRESHOLD = 0.45                      # minimum similarity to count as a match
SCALES = np.linspace(0.5, 1.5, 21)    # sizes to try

count = 0

for scale in SCALES:
    resized = cv2.resize(waldo_gray, None, fx=scale, fy=scale)
    h, w = resized.shape
    
    result = cv2.matchTemplate(scene_gray, resized, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(result >= THRESHOLD)
    for x, y in zip(xs, ys):
        cv2.rectangle(scene, (x, y), (x + w, y + h), (0, 0, 255), 2)
        count += 1

print(f'Found {count} match(es)')
plt.imshow(cv2.cvtColor(scene, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()