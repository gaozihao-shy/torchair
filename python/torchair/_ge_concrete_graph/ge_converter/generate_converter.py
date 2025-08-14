# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import textwrap
import argparse
from pathlib import Path
from typing import List, Dict
import yaml


def calculate_param(rule: Dict):
    params = []
    param_inputs = []
    param_outputs = []
    param_attrs = []

    for i in rule['inputs']:
        param = f"{i['name']}:{i['type']}"
        param_input = f"'{i['name']}':{i['name']}"
        if 'default' in i:
            param += f"= {i['default']}"
        params.append(param)
        param_inputs.append(param_input)
    
    for attr in rule.get('attrs', []):
        param = f"{attr['name']}:{attr['type']}"
        param_attr = f"'{attr['name']}':ge.attr.{attr['ascendtype']}({attr['default']})"
        if 'default' in attr:
            param += f"= {attr['default']}"
        params.append(param)
        param_attrs.append(param_attr)

    for output in rule['outputs']:
        param = f"{output['name']}:{output['type']}"
        param_output = f"'{output['name']}'"
        if 'default' in output:
            param += f"= {output['default']}"
        params.append(param)
        if output['name'] != 'meta_outputs':
            param_outputs.append(param_output)
    
    return params, param_inputs, param_outputs, param_attrs


def generate_converter_code(rule: Dict, preview: bool = False) -> str:
    func_name = f"converter_{rule['name'].replace('.', '_')}"
    params, param_inputs, param_outputs, param_attrs = calculate_param(rule)
        
    imports = textwrap.dedent('''\
    # Auto-generated from {aten_op}, DO NOT EDIT
    from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload,
    )
    import torch
    import torchair.ge as ge
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    from torchair.ge._ge_graph import Tensor, TensorSpec''').format(aten_op=rule['name'])

    function = textwrap.dedent('''\
    @register_fx_node_ge_converter({aten_op})
    def {func_name}(
        {params}
    ):
        return ge.custom_op(
            {ascendir},
            inputs={inputs},
            outputs=[{outputs}],
            attrs={attrs}
            )
    ''').format(
        aten_op=rule['name'],
        func_name=func_name,
        params=",\n   ".join(params),
        ascendir="'" + rule['ascendir'] + "'",
        inputs="{" + ",\n           ".join(param_inputs) + "}",
        outputs=",".join(param_outputs),
        attrs="{" + ",\n           ".join(param_attrs) + "}"
    )
    
    code = f"{imports}\n\n{function}"

    if preview:
        return None
    return code


def create_init_file(output_dir: Path):
    init_content = f'''\
import os
import pkgutil
import importlib

__all__ = list(module for _, module, _ in pkgutil.iter_modules([os.path.dirname(__file__)]))

for name in __all__:
    module_name = "torchair._ge_concrete_graph.ge_converter.onetoone." + name
    try:
        importlib.import_module(module_name)
    except AttributeError:
        pass
'''

    init_path = output_dir / "__init__.py"
    init_path.write_text(init_content)


def process_yaml_file(yaml_path: Path, output_dir: Path, preview: bool):
    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    if not preview:
        output_dir.mkdir(parents=True, exist_ok=True)
        create_init_file(output_dir)
    
    if config['converters'] is not None:
        for rule in config['converters']:
            code = generate_converter_code(rule, preview)
            if not preview and code:
                output_file = output_dir / f"{rule['name'].replace('.', '_')}.py"
                output_file.write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='GE Converter Generator')
    parser.add_argument('--yaml', required=True, help='输入yaml文件路径')
    parser.add_argument('--output', help='输出目录路径（预览模式不需要）')
    parser.add_argument('--preview', action='store_true', help='仅预览不生成文件')
    args = parser.parse_args()

    if not args.preview and not args.output:
        parser.error("生成模式需要指定 --output 参数")

    process_yaml_file(
        yaml_path=Path(args.yaml),
        output_dir=Path(args.output) if args.output else None,
        preview=args.preview
    )