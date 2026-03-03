"""
评估已保存的最优模型效果
运行方式: python eval_model.py
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), 'model'))

import yaml
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from model.multi_task_graph_router import graph_router_prediction
from data_processing.utils import loadjson, loadpkl
from model.graph_nn import form_data, EncoderDecoderNet
import json, re

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

with open("configs/config.yaml", 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 加载数据 ----------
data_df = pd.read_csv(config['saved_router_data_path'])
llm_description = loadjson(config['llm_description_path'])
llm_names = list(llm_description.keys())
num_llms = len(llm_names)
num_query = int(len(data_df) / num_llms)

llm_description_embedding = loadpkl(config['llm_embedding_path'])

# 解析 query_embedding
unique_index_list = list(range(0, len(data_df), num_llms))
def parse_embedding(raw):
    raw = re.sub(r'\s+', ', ', raw.strip())
    try:
        return json.loads(raw)[0]
    except:
        return json.loads(raw.replace("[[,", "[["))[0]

query_embedding_list = np.array([parse_embedding(v) for v in data_df['query_embedding'].tolist()])[unique_index_list]
task_embedding_list  = np.array([parse_embedding(v) for v in data_df['task_description_embedding'].tolist()])[unique_index_list]
effect_list  = np.array(data_df['effect'].tolist())
cost_list    = np.array(data_df['cost'].tolist())
raw_cost_list = np.array(data_df['raw_cost'].tolist()) if 'raw_cost' in data_df.columns else cost_list.copy()

# ---------- scenario 合成标签 ----------
scenario = config['scenario']
if scenario == "Performance First":
    combined_effect = 1.0 * effect_list - 0.0 * cost_list
elif scenario == "Balance":
    combined_effect = 0.5 * effect_list - 0.5 * cost_list
else:  # Cost First
    combined_effect = 0.2 * effect_list - 0.8 * cost_list

combined_edge = np.concatenate((cost_list.reshape(-1,1), combined_effect.reshape(-1,1)), axis=1)
label = np.eye(num_llms)[np.argmax(combined_effect.reshape(-1, num_llms), axis=1)].reshape(-1, 1)

edge_org_id = [num for num in range(num_query) for _ in range(num_llms)]
edge_des_id = list(range(edge_org_id[0], edge_org_id[0] + num_llms)) * num_query

# ---------- 数据集切分（与训练保持一致）----------
num_task = config['num_task']
query_per_task = int(num_query / num_task)
split_ratio = config['split_ratio']
train_size = int(query_per_task * split_ratio[0])
val_size   = int(query_per_task * split_ratio[1])
test_size  = int(query_per_task * split_ratio[2])

train_idx, test_idx = [], []
for task_id in range(num_task):
    start = task_id * query_per_task * num_llms
    train_idx.extend(range(start, start + train_size * num_llms))
    test_idx.extend(range(start + (train_size + val_size) * num_llms,
                          start + (train_size + val_size + test_size) * num_llms))

mask_train = torch.zeros(len(edge_org_id))
mask_train[train_idx] = 1
mask_test  = torch.zeros(len(edge_org_id))
mask_test[test_idx]  = 1
mask_val   = mask_train  # val_size=0 时 fallback

# ---------- 构建图数据 ----------
fd = form_data(device)
data_test = fd.formulation(
    task_id=task_embedding_list,
    query_feature=query_embedding_list,
    llm_feature=llm_description_embedding,
    org_node=edge_org_id, des_node=edge_des_id,
    edge_feature=effect_list, edge_mask=mask_test,
    label=label, combined_edge=combined_edge,
    raw_cost=raw_cost_list,
    train_mask=mask_train, valide_mask=mask_val, test_mask=mask_test
)

# ---------- 加载最优模型 ----------
query_dim = query_embedding_list.shape[1]
llm_dim   = llm_description_embedding.shape[1]

model = EncoderDecoderNet(
    query_feature_dim=query_dim,
    llm_feature_dim=llm_dim,
    hidden_features=config['embedding_dim'],
    in_edges=config['edge_dim']
).to(device)

model.load_state_dict(torch.load(config['model_path'], map_location=device))
model.eval()

# ---------- 推理 ----------
mask       = torch.tensor(data_test.edge_mask, dtype=torch.bool)
edge_can_see = torch.logical_or(mask_val.bool(), mask_train.bool())

with torch.no_grad():
    edge_predict = model(
        task_id=data_test.task_id,
        query_features=data_test.query_features,
        llm_features=data_test.llm_features,
        edge_index=data_test.edge_index,
        edge_mask=mask,
        edge_can_see=edge_can_see,
        edge_weight=data_test.combined_edge
    )

edge_predict_reshaped = edge_predict.reshape(-1, num_llms)
max_idx    = torch.argmax(edge_predict_reshaped, dim=1)
value_test = data_test.edge_attr[mask].reshape(-1, num_llms)
label_idx  = torch.argmax(value_test, dim=1)
row_indices = torch.arange(len(value_test))

# ---------- 计算指标 ----------
effect_predict = value_test[row_indices, max_idx].mean().item()
effect_oracle  = value_test[row_indices, label_idx].mean().item()
raw_cost_test  = data_test.raw_cost[mask].reshape(-1, num_llms)
avg_cost_pred  = raw_cost_test[row_indices, max_idx].mean().item()
avg_cost_oracle= raw_cost_test[row_indices, label_idx].mean().item()

accuracy = (max_idx == label_idx).float().mean().item()
f1 = f1_score(label_idx.cpu().numpy(), max_idx.cpu().numpy(), average='macro')

# 各 LLM 被选中次数
selected_counts = {llm_names[i]: (max_idx == i).sum().item() for i in range(num_llms)}

print("=" * 55)
print(f"  模型路径     : {config['model_path']}")
print(f"  Scenario     : {scenario}")
print(f"  测试样本数   : {len(value_test)}")
print("=" * 55)
print(f"  Effect (路由器选择) : {effect_predict:.4f}")
print(f"  Effect (Oracle最优) : {effect_oracle:.4f}")
print(f"  Avg Cost 路由器($)  : {avg_cost_pred:.6f}")
print(f"  Avg Cost Oracle($)  : {avg_cost_oracle:.6f}")
print(f"  Accuracy            : {accuracy:.4f}")
print(f"  Macro F1            : {f1:.4f}")
print("=" * 55)
print("  各 LLM 选中次数:")
for name, cnt in sorted(selected_counts.items(), key=lambda x: -x[1]):
    print(f"    {name:<45} {cnt}")
print("=" * 55)
