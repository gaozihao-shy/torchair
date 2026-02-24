"""
Split 优化对比：split+getitem vs slice view
"""
import operator
import copy
import torch
from torch.fx.experimental.proxy_tensor import make_fx


# ============================================================
# 1. 简单模型：split 后各分支做 relu
# ============================================================
def model(x):
    t0, t1, t2 = torch.split(x, [128, 256, 128], dim=0)
    return torch.relu(t0), torch.relu(t1), torch.relu(t2)


# ============================================================
# 2. Split 优化：split+getitem → slice view
# ============================================================
def optimize_split(gm):
    split_targets = {torch.ops.aten.split.Tensor, torch.ops.aten.split_with_sizes.default}

    for node in list(gm.graph.nodes):
        if node.op != 'call_function' or node.target not in split_targets:
            continue

        input_tensor = node.args[0]
        meta_val = node.meta.get('val', [])
        sizes = [int(t.shape[0]) for t in meta_val]

        getitems = {u.args[1]: u for u in list(node.users)
                    if u.op == 'call_function' and u.target == operator.getitem}

        offset = 0
        for i, size in enumerate(sizes):
            if i in getitems:
                with gm.graph.inserting_before(getitems[i]):
                    slice_node = gm.graph.call_function(
                        torch.ops.aten.slice.Tensor,
                        args=(input_tensor, 0, offset, offset + size))
                getitems[i].replace_all_uses_with(slice_node)
                gm.graph.erase_node(getitems[i])
            offset += size

        if len(node.users) == 0:
            gm.graph.erase_node(node)

    gm.graph.lint()
    gm.recompile()
    return gm


# ============================================================
# 3. 对比
# ============================================================
x = torch.randn(512, 1024)
gm = make_fx(model, tracing_mode="fake")(x)

print("=" * 50)
print("  优化前 (split + getitem)")
print("=" * 50)
gm.graph.print_tabular()

gm_opt = optimize_split(copy.deepcopy(gm))

print("\n" + "=" * 50)
print("  优化后 (slice view)")
print("=" * 50)
gm_opt.graph.print_tabular()

# 正确性验证
x_test = torch.randn(512, 1024)
for a, b in zip(gm(x_test), gm_opt(x_test)):
    assert torch.allclose(a, b)
print("\n正确性验证: PASS")
