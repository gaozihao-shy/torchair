
class _Tensor:
    def __init__(self, graph, handle):
        self.graph = graph
        self.handle = handle

        self._size = None
        self._dtype = None

    def __add__(self, other):
        from torchair._ast.ops import add
        return add(self, other)

    def __sub__(self, other):
        from torchair._ast.ops import sub
        return sub(self, other)

    def __mul__(self, other):
        from torchair._ast.ops import mul
        return mul(self, other)

    def __truediv__(self, other):
        from torchair._ast.ops import div
        return div(self, other)

    def __repr__(self):
        return f"Tensor(id={self.handle}, dtype={self.dtype}, shape={self.shape})"

    @property
    def shape(self):
        return self.size()

    @property
    def dtype(self):
        if self._dtype is None:
            self._dtype, self._size = self.graph.get_tensor_dtype_and_dims(self)
        return self._dtype

    def size(self):
        if self._size is None:
            self._dtype, self._size = self.graph.get_tensor_dtype_and_dims(self)
        return self._size
