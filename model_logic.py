import cupy as cp

class CNNLayerLogic:
    def __init__(self, num_filters=32, filter_size=3):
        self.num_filters = num_filters
        self.filters = cp.random.randn(num_filters, filter_size, filter_size).astype(cp.float32) * 0.1

    def convolution(self, image):
        f_n, f_h, f_w = self.filters.shape
        img_h, img_w = image.shape
        out_h, out_w = img_h - f_h + 1, img_w - f_w + 1
        shape = (out_h, out_w, f_h, f_w)
        strides = (image.strides[0], image.strides[1], image.strides[0], image.strides[1])
        patches = cp.lib.stride_tricks.as_strided(image, shape=shape, strides=strides)
        output = cp.tensordot(patches, self.filters, axes=((2, 3), (1, 2)))
        return output.transpose(2, 0, 1)

    def relu(self, x):
        return cp.maximum(0, x)

    def max_pooling(self, image, size=2, stride=2):
        num_f, h, w = image.shape
        out_h = (h - size) // stride + 1
        out_w = (w - size) // stride + 1
        shape = (num_f, out_h, out_w, size, size)
        strides = (image.strides[0], image.strides[1]*stride, image.strides[2]*stride, image.strides[1], image.strides[2])
        windows = cp.lib.stride_tricks.as_strided(image, shape=shape, strides=strides)
        return cp.max(windows, axis=(3, 4))

    def flatten(self, x):
        return x.flatten()