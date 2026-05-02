import cupy as cp

class CNNLayerLogic:
    def __init__(self, filter_size=3):
        self.filter = cp.random.randn(filter_size, filter_size) * 0.1

    def convolution(self, image):
        img_h, img_w = image.shape
        f_h, f_w = self.filter.shape
        output = cp.zeros((img_h - f_h + 1, img_w - f_w + 1))
        
        for i in range(output.shape[0]):
            for j in range(output.shape[1]):
                region = image[i:i+f_h, j:j+f_w]
                output[i, j] = cp.sum(region * self.filter)
        return output

    def relu(self, x):
        return cp.maximum(0, x)

    def max_pooling(self, image, size=2, stride=2):
        h, w = image.shape
        out_h = (h - size) // stride + 1
        out_w = (w - size) // stride + 1
        output = cp.zeros((out_h, out_w))
        
        for i in range(0, out_h):
            for j in range(0, out_w):
                region = image[i*stride:i*stride+size, j*stride:j*stride+size]
                output[i, j] = cp.max(region)
        return output

    def flatten(self, x):
        return x.flatten()