import json
import re
from typing import List
import torch

from torchair.ge_concrete_graph.ge_ir_pb2 import GraphDef


def generate_atc_config(file_path, file_name, world_ranklist: List, group_list: List):
    model_relation_config = {"deploy_config": [], "model_name_to_instance_id": [],
                             "comm_group": [], "rank_table": []}
    rank = None
    try:
        rank = torch.distributed.get_rank()
    except:
        raise "generate_atc_config must in frontend segmentation"

    if str(rank) != "0":
        return

    substring = str(rank) + ".air"
    file_name = file_name.replace(substring, "")

    for rankid in world_ranklist:
        deploy_config_dict = {}
        deploy_config_dict["submodel_name"] = file_name + str(rankid) + ".air"
        deploy_config_dict["deploy_device_id_list"] = "0:0:" + str(rankid)
        model_relation_config["deploy_config"].append(deploy_config_dict)

        model_name_to_instance_id_dict = {}
        model_name_to_instance_id_dict["submodel_name"] = file_name + \
            str(rankid) + ".air"
        model_name_to_instance_id_dict["model_instance_id"] = rankid
        model_relation_config["model_name_to_instance_id"].append(
            model_name_to_instance_id_dict)

        rank_table_dict = {}
        rank_table_dict["rank_id"] = rankid
        rank_table_dict["model_instance_id"] = rankid
        model_relation_config["rank_table"].append(rank_table_dict)

    for group_tuple in group_list:
        comm_group_dict = {}
        comm_group_dict["group_name"] = group_tuple[0]
        comm_group_dict["group_rank_list"] = str(group_tuple[1])
        model_relation_config["comm_group"].append(comm_group_dict)

    with open(file_path + "/model_relation_config.json", 'w') as write_f:
        json.dump(model_relation_config, write_f, indent=4, ensure_ascii=False)

    numa_config = {"cluster": [{"cluster_nodes": [{"node_id": 0, "node_type": "ATLAS800", "ipaddr": "0.0.0.0",
                                                   "port": 2509, "item_list": []}],
                                "nodes_toplogy": {}}],
                   "item_def": [{"item_type": "Ascend"}]}

    for rankid in world_ranklist:
        item = {}
        item["item_id"] = rankid
        item["device_id"] = rankid
        item["ipaddr"] = "0.0.0.0"
        numa_config["cluster"][0]["cluster_nodes"][0]["item_list"].append(item)
    with open(file_path + "/numa_config.json", 'w') as write_f:
        json.dump(numa_config, write_f, indent=4, ensure_ascii=False)

    return


def get_grouplist_from_graph(graph: GraphDef):
    group_list = []
    for op in graph.op:
        if op.type == "HcomAllReduce" or op.type == "HcomReduceScatter":
            str_groupname = str(op.attr["group"])
            str_ranklist = str(op.attr["ranklist"])
            groupname = re.findall(r'"([^"]*)"', str_groupname)[0]

            def get_ranklist(str):
                ranklist = []
                for line in str.splitlines():
                    match = re.search(r"i: (\d+)", line)
                    if match:
                        ranklist.append(int(match.group(1)))
                return ranklist
            ranklist = get_ranklist(str_ranklist)

            group_list.append((groupname, ranklist))
    return group_list
