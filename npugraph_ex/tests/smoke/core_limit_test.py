import unittest
import torch

class CoreLimitTest(unittest.TestCase):
    def test_npugraph_ex_device_limit(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4, cube_num, vector_core_num):
                torch.npu.set_device_limit(0, cube_num, vector_core_num)
                _dict = torch.npu.get_device_limit(0)
                cube_num_output = _dict['cube_core_num']
                vector_core_num_output = _dict['vector_core_num']
                mm_result = torch.mm(in3, in4)
                add_result = torch.add(in1, in2)
                return add_result, mm_result, cube_num_output, vector_core_num_output

        model = torch.compile(Model().npu(), backend="npugraph_ex", dynamic=False, fullgraph=False)
        in1 = torch.randn(2, 2, dtype=torch.float16).npu()
        in2 = torch.randn(2, 2, dtype=torch.float16).npu()
        in3 = torch.randn(2, 2, dtype=torch.float16).npu()
        in4 = torch.randn(2, 2, dtype=torch.float16).npu()
        cube_num = 2
        vector_core_num = 3
        _, _, cube_num_output, vector_core_num_output = model(in1, in2, in3, in4, cube_num, vector_core_num)
        self.assertTrue(cube_num_output == cube_num)
        self.assertTrue(vector_core_num_output == vector_core_num)

    def test_npugraph_ex_set_and_reset_stream_limit_multstream(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4, cube_num, vector_core_num):
                stream = torch.npu.Stream()
                torch.npu.set_stream_limit(stream, cube_num, vector_core_num)
                _dict = torch.npu.get_stream_limit(stream)
                set_cube_num_output = _dict['cube_core_num']
                set_vector_core_num_output = _dict['vector_core_num']
                torch.npu.reset_stream_limit(stream)
                with torch.npu.stream(stream):
                    mm1_result = torch.mm(in3, in4)
                    add1_result = torch.add(in1, in2)
                mm_result = torch.mm(in3, in4)
                add_result = torch.add(in1, in2)
                return add_result, mm_result, mm1_result, add1_result, set_cube_num_output, set_vector_core_num_output

        model = torch.compile(Model().npu(), backend="npugraph_ex", dynamic=False, fullgraph=False)
        in1 = torch.randn(2, 2, dtype=torch.float16).npu()
        in2 = torch.randn(2, 2, dtype=torch.float16).npu()
        in3 = torch.randn(2, 2, dtype=torch.float16).npu()
        in4 = torch.randn(2, 2, dtype=torch.float16).npu()
        cube_num = 2
        vector_core_num = 3
        _, _, _, _, set_cube_num_output, set_vector_core_num_output = model(in1, in2, in3, in4, cube_num, vector_core_num)
        self.assertTrue(set_cube_num_output == cube_num)
        self.assertTrue(set_vector_core_num_output == vector_core_num)


    def test_npugraph_ex_set_stream_limit_current_stream(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4, cube_num, vector_core_num):
                stream = torch.npu.current_stream()
                torch.npu.set_stream_limit(stream, cube_num, vector_core_num)
                _dict = torch.npu.get_stream_limit(stream)
                set_cube_num_output = _dict['cube_core_num']
                set_vector_core_num_output = _dict['vector_core_num']
                torch.npu.reset_stream_limit(stream)
                mm_result = torch.mm(in3, in4)
                add_result = torch.add(in1, in2)
                return add_result, mm_result, set_cube_num_output, set_vector_core_num_output

        model = torch.compile(Model().npu(), backend="npugraph_ex", dynamic=False, fullgraph=False)
        in1 = torch.randn(2, 2, dtype=torch.float16).npu()
        in2 = torch.randn(2, 2, dtype=torch.float16).npu()
        in3 = torch.randn(2, 2, dtype=torch.float16).npu()
        in4 = torch.randn(2, 2, dtype=torch.float16).npu()
        cube_num = 2
        vector_core_num = 3
        _, _, set_cube_num_output, set_vector_core_num_output = model(in1, in2, in3, in4, cube_num, vector_core_num)
        self.assertTrue(set_cube_num_output == cube_num)
        self.assertTrue(set_vector_core_num_output == vector_core_num)


if __name__ == '__main__':
    unittest.main()