from collections import defaultdict

_DECLARED_SUPPORTED_OPS = defaultdict(lambda: None)


def declare_supported(aten_op, supported_cases):
    """
    adding test case to compare precision between aten op and ast op.
    :param aten_op: aten op name
    :param supported_cases: List. first is the output, others are op input parameters. Note: only support one test case
                            due to ast limitation¡¾ONLY one graph in a python thread¡¿.
    :return:
    """

    def add_testcase(ast_op):
        _DECLARED_SUPPORTED_OPS.update({aten_op: (ast_op, supported_cases)})
        return ast_op

    return add_testcase


def _declare_supported_ops():
    return _DECLARED_SUPPORTED_OPS
