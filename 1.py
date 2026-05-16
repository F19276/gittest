from pymilvus import MilvusClient, DataType
import requests

def get_embedding(text):
    response = requests.post(
        'http://localhost:11434/api/embeddings',
        json={'model': 'qwen3-embedding:0.6b', 'prompt': text}
    )
    return response.json()['embedding'] if response.status_code == 200 else None

print("✅ 使用 Ollama Qwen3-Embedding 模型\n")

client = MilvusClient(uri="http://localhost:19530")
collection_name = "demo_docs"

# 删除已存在的 collection
if client.has_collection(collection_name):
    client.drop_collection(collection_name)

# 获取向量维度
test_vector = get_embedding("test")
vector_dim = len(test_vector)
print(f"📊 向量维度: {vector_dim}")

# 显式创建 schema
schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=vector_dim)
schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)

# 创建 collection
index_params = client.prepare_index_params()
index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")

client.create_collection(
    collection_name=collection_name,
    schema=schema,
    index_params=index_params
)
print(f"✅ 创建 Collection: {collection_name}\n")

# 准备数据
documents = [
    "我喜欢吃苹果，它富含维生素C",
    "Python 是一种流行的编程语言，常用于数据科学",
    "Milvus 是一个高效的向量数据库，适合 AI 应用",
    "今天天气真好，适合出去散步",
    "机器学习是人工智能的一个分支"
]

print("🔄 生成向量并插入数据...")
data = []
for doc in documents:
    emb = get_embedding(doc)
    data.append({"vector": emb, "text": doc})
    print(f"  ✓ {doc[:30]}...")

result = client.insert(collection_name, data)
print(f"✅ 成功插入 {result['insert_count']} 条数据\n")

# 检索
query = "水果的营养价值"
query_vector = get_embedding(query)

search_results = client.search(
    collection_name=collection_name,
    data=[query_vector],
    limit=3,
    output_fields=["text"]
)

print(f"🔍 查询: '{query}'\n")
print("📊 检索结果:")
for i, res in enumerate(search_results[0], 1):
    print(f"{i}. 相似度: {res['distance']:.4f} | {res['entity']['text']}")

print("\n✅ 完成！")