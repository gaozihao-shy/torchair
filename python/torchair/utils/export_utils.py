import os
import torch

from torchair.core.utils import logger
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.ge_graph import torch_type_to_ge_type
from torchair.ge_concrete_graph.ge_graph import compat_as_bytes


def _get_now_time():
    import datetime
    now = datetime.datetime.now()
    formated_time = now.strftime("%Y-%m-%d %H:%M:%S")
    return formated_time


def _get_subpath(export_path_dir):
    rank = None
    try:
        rank = torch.distributed.get_rank()
    except:
        logger.info(f'not frontend segmentation')

    if rank is not None:
        export_path_subdir = export_path_dir + "/" + "rank_" + str(rank)
    else:
        export_path_subdir = export_path_dir

    logger.info(f'export_path_subdir is {export_path_subdir}')
    return export_path_subdir


def _get_export_file_name(export_name):
    rank = None
    try:
        rank = torch.distributed.get_rank()
    except:
        logger.info(f'not frontend segmentation')

    if rank is not None:
        export_file_name = export_name + str(rank) + ".air"
    else:
        export_file_name = export_name + ".air"

    logger.info(f'get_export_file_name is {export_file_name}')
    return export_file_name


def _is_weight_externalized(inputs, weight_name, export_graph):
    weight_size = 0
    protobuf_size = 0
    weight_externalized = False
    # protobuf max size 2G and reserve 20M of space to avoid file enlargement during _normalize_ge_graph
    max_protobuf_size = (2048 - 20) * 1024 * 1024
    print(_get_now_time() + ' start analyze whether weight externalized')
    for i, inp in enumerate(inputs):
        if id(inp) in weight_name:
            # ge.const is more time-consuming
            # so, based on existing information, we exit the loop as soon as possible
            weight_size += inp.element_size() * inp.nelement()
            # ge has attr data and _readable_value, so protobuf_size at least twice weight size
            if weight_size * 2 > max_protobuf_size:
                weight_externalized = True
                print('')
                print(_get_now_time() + 'analyze progress 100%')
                logger.info(f'export: weight_size * 2 > max_protobuf_size weight_size = {weight_size} , ' + \
                            f'max_protobuf_size {max_protobuf_size}, ' + \
                            f'and weight_externalized is {weight_externalized}')
                return weight_externalized

            y = ge.Const(inp,
                         dtype=torch_type_to_ge_type(inp.dtype),
                         name=export_graph.op[i].name)

            protobuf_size += y.node.ByteSize()
            print('\r analyze progress {0}%'.format(
                  min(100, int((i + 1) / len(inputs) * 100))), end='')

            if protobuf_size > max_protobuf_size:
                weight_externalized = True
                print('')
                print(_get_now_time() + 'analyze progress 100%')
                logger.info(f'export: protobuf_size > max_protobuf_size protobuf_size = {protobuf_size} , ' + \
                            f'max_protobuf_size {max_protobuf_size}, ' + \
                            f'and weight_externalized is {weight_externalized}')
                return weight_externalized

    size = export_graph.ByteSize()

    if protobuf_size + size > max_protobuf_size:
        weight_externalized = True
    logger.info(f'export: origin protobuf size {size} , ' + \
                f'protobuf_size and weight to const size {protobuf_size + size}, ' + \
                f'and weight_externalized is {weight_externalized}')
    return weight_externalized


def _trans_export_protobuf(inputs, export_graph, file_path, config):
    weight_name = config.export_config.weight_name
    inputs_name = config.export_config.inputs_name
    num_weight_in_graph = 0

    weight_externalized = _is_weight_externalized(inputs, weight_name, export_graph)

    for i, inp in enumerate(inputs):
        if id(inp) in weight_name:
            assert inp.is_contiguous()
            logger.debug(f'  Weight {i} dtype: {inp.dtype} shape: {inp.shape}')
            if weight_externalized:
                file_id = weight_name[id(inp)]
                y = ge.FileConstant(shape=list(inp.shape),
                                    dtype=torch_type_to_ge_type(inp.dtype),
                                    file_path=file_path + "/" + file_id.replace(".", "_"),
                                    node_name=export_graph.op[i].name)
            else:
                y = ge.Const(inp,
                             dtype=torch_type_to_ge_type(inp.dtype),
                             name=export_graph.op[i].name)
            export_graph.op[i].Clear()
            export_graph.op[i].MergeFrom(y.node)
            num_weight_in_graph += 1
        if id(inp) in inputs_name:
            logger.debug(f'  Input {i} dtype: {inp.dtype} shape: {inp.shape}')
            export_graph.op[i].attr["use_define_name"].s = compat_as_bytes(inputs_name[id(inp)])
    return weight_externalized, num_weight_in_graph


def _save_weight2file(inputs, file_path, weight_name, num_weight_in_graph):
    logger.info(f'save Weight tensor to file...')
    saved_num = 0
    for i, inp in enumerate(inputs):
        if id(inp) in weight_name:
            file_id = weight_name[id(inp)]
            file_path_and_name = file_path + "/" + file_id.replace(".", "_")
            if inp.dtype is torch.bfloat16:
                with open(file_path_and_name, "w") as f:
                    # args1: True mean save as readable not tar.gz or other
                    # args2: False mean not save data len
                    inp.storage()._write_file(f, True, False, torch._utils._element_size(torch.bfloat16))
            else:
                inp.numpy(force=True).tofile(file_path_and_name)
            saved_num += 1
            print('\r torchair dynamo export save weight {0}% {1}/{2}'.format(
                  min(100, int(saved_num / num_weight_in_graph * 100)), saved_num, num_weight_in_graph), end='')
    print(" ")
    logger.info(f'save Weight tensor to file over...')


def trans_pb_and_save_weight(inputs, config, export_graph):
    file_path = config.export_config.export_path_dir
    sub_file_path = _get_subpath(file_path)
    file_name_air = _get_export_file_name(config.export_config.export_name)

    if os.path.exists(sub_file_path) is False:
        os.makedirs(sub_file_path, exist_ok=True)

    weight_externalized, num_weight_in_graph = _trans_export_protobuf(inputs, export_graph, file_path, config)

    if weight_externalized:
        _save_weight2file(inputs, sub_file_path, config.export_config.weight_name, num_weight_in_graph)
    return file_path, sub_file_path, file_name_air
