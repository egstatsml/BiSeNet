import numpy
import cv2
import matplotlib.pyplot as plt

import argparse
parse = argparse.ArgumentParser()
parse.add_argument('--img-path', dest='img_path', type=str, default='./example.png',)
args = parse.parse_args()

fs = cv2.FileStorage(args.img_path, cv2.FILE_STORAGE_READ)
fn = fs.getNode('uncertainty')
data = fn.mat()
# im = data.reshape(150, 640, 640) # ade20k
# im = data.reshape(19, 720, 960)
im = data.reshape(19, 512, 1024)
print(im)
plt.figure()
for i in range(im.shape[0]):
    plt.imshow(im[i, :, :])
    plt.title(f"{i}")
    plt.show()
