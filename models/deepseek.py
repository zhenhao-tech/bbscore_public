import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np

class DeepSeekWrapper:
    def __init__(self, model_size="8b", device="auto"):
        # 1. 严格的模型映射
        model_map = {
            "8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
            "14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            "32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
        }
        
        self.model_id = model_map.get(str(model_size).lower())
        if not self.model_id:
            raise ValueError(f"Unknown model size: {model_size}. Choose from 8b, 14b, 32b.")
            
        print(f"🚀 [BBScore] Loading DeepSeek-R1-{model_size} from {self.model_id}...")

        # --- 🔧 BBScore 框架所有必需的“零件”属性 ---
        self.postprocess_fn = None  
        self.static = False
        self.slug = self.model_id.split('/')[-1]
        self.commit = "main"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # --- �� ---

        # 2. 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 3. 加载模型（使用 bfloat16 保证精度）
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map=device,
            output_hidden_states=True,
            trust_remote_code=True
        )
        self.model.eval()

    # --- 🧩 BBScore 核心适配接口 ---
    
    def layers(self):
        """解决 ValueError: Layer all not found。告知框架我们支持 'all' 逻辑"""
        return ['all']

    def get_model(self, model_id=None):
        """框架访问底层 PyTorch 模型对象"""
        return self.model

    def get_preprocessing(self):
        """返回 Identity 变换，文本模型不需要图像预处理"""
        return lambda x: x
    
    @property
    def identifier(self):
        """用于结果文件命名的唯一标识符"""
        return f"deepseek-{self.slug}"

    # --- 🧠 特征提取逻辑 ---

    def __call__(self, sentences, layers=None):
        """
        核心提取函数。
        layers 参数虽然在代码内部我们默认返回全部，但为了兼容框架调用必须保留。
        """
        if isinstance(sentences, str):
            sentences = [sentences]
            
        # 编码输入
        inputs = self.tokenizer(
            sentences, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # 提取 hidden_states：(num_layers, batch, seq_len, hidden_dim)
        all_layer_features = []
        mask = inputs['attention_mask']

        for layer_hs in outputs.hidden_states:
            # 执行均值池化 (Mean-Pooling)，排除 Padding Token 干扰
            expanded_mask = mask.unsqueeze(-1).expand(layer_hs.size()).float()
            sum_embeddings = torch.sum(layer_hs * expanded_mask, 1)
            count_mask = torch.clamp(expanded_mask.sum(1), min=1e-9)
            mean_pooled = (sum_embeddings / count_mask).cpu().numpy()
            all_layer_features.append(mean_pooled)
            
        # 返回形状: (num_layers, batch_size, hidden_dim)
        # BBScore 会根据 --layer all 自动处理这里的 33 层数据
        return np.array(all_layer_features)
