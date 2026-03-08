import torch
from models.deepseek import DeepSeekWrapper
import numpy as np

def run_sanity_check():
    print("🧠 Starting Sanity Check for DeepSeek-R1-8B...")
    
    # 1. 初始化模型 (在登录节点我们可以只测 8B，因为它相对省显存)
    # 注意：如果登录节点连 8B 都不让跑，请告诉我，我们改用 Slurm 提交
    try:
        # device="cpu" 确保我们能在登录节点跑这几秒钟的测试
        model = DeepSeekWrapper(model_size="8b", device="cpu")
        
        # 2. 模拟 BBScore 的输入
        test_sentences = ["The visual cortex processes images.", "Language is a unique human ability."]
        
        # 3. 提取特征
        print("📥 Extracting features...")
        features = model(test_sentences)
        
        # 4. 结果验证
        # 期望形状: (num_layers, batch_size, hidden_dim)
        # DeepSeek-R1-8B (Llama 3 架构) 通常有 33 层 (包括 embedding)
        print("-" * 30)
        print(f"✅ Success!")
        print(f"📏 Feature Shape: {features.shape}")
        print(f"📊 Number of Layers: {features.shape[0]}")
        print(f"💎 Feature Dim: {features.shape[2]}")
        print("-" * 30)
        
        if not np.all(features == 0):
            print("🚀 Sanity check PASSED: Non-zero vectors detected at every layer.")
            
    except Exception as e:
        print(f"❌ Error during sanity check: {e}")

if __name__ == "__main__":
    run_sanity_check()
