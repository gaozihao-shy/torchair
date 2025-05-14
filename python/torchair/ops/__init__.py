import torch


def npu_fused_infer_attention_score(*args, **kwargs):
    from ._npu_fused_infer_attention_score import _npu_fused_infer_attention_score
    return _npu_fused_infer_attention_score(*args, **kwargs)

def npu_fused_infer_attention_v2(*args, **kwargs):
    from ._npu_fused_infer_attention_v2 import _npu_fused_infer_attention_v2
    return _npu_fused_infer_attention_v2(*args, **kwargs)

def npu_print(*args, summarize_size=3):
    from ._print_ops import _npu_print
    return _npu_print(*args, summarize_size=summarize_size)


"""
Use external_event with caution! The npu_create_tagged_external_event function builds upon external_event by using a
tag attribute to identify uniqueness, aiming to reconstruct external_event in cache mode.

If external_event is to be reused, strict matching relationships must be carefully controlled.
for example, across three streams:

stream A: ----ext_event1.record()------------------------------ext_event2.record()--------------------------------------              
                       
stream B: --------------------ext_event1.wait()-------------------------------------------------------------------------

stream C:---------------------------------------------------------------------------ext_event2.wait()-------------------

if ext_event1 and ext_event2 are reused in stream A and stream C, the behavior of stream B will be unpredictable. 
because ext_event1 will activate ext_event2 in stream C(ext_event1 and ext_event2 are reused—they represent 
the same event resource).
"""
def npu_create_tagged_external_event(tag: str):
    from ._external_event import _npu_create_tagged_external_event
    return _npu_create_tagged_external_event(tag)


def npu_tagged_event_record(event):
    from ._external_event import _npu_tagged_event_record
    return _npu_tagged_event_record(event)


def npu_tagged_event_wait(event):
    from ._external_event import _npu_tagged_event_wait
    return _npu_tagged_event_wait(event)


def npu_tagged_event_reset(event):
    from ._external_event import _npu_tagged_event_reset
    return _npu_tagged_event_reset(event)