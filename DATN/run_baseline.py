import os
import sys
import argparse

# Đảm bảo import được các module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from common.config import OPENAI_API_KEY, MODEL_NAME
from baselines.game24.eval import Game24Evaluator
from baselines.blocksworld.eval import BlocksworldEvaluator

EVALUATOR_MAP = {
    "game24": Game24Evaluator,
    "blocksworld": BlocksworldEvaluator
}

def main():
    parser = argparse.ArgumentParser(description="Professional Runner for Baseline Evaluation")
    parser.add_argument(
        "--dataset", 
        type=str, 
        choices=["game24", "blocksworld", "all"], 
        default="all", 
        help="Chọn dataset để test"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default=MODEL_NAME, 
        help="Tên model (VD: gpt-4o-mini, llama-3)"
    )
    parser.add_argument(
        "--api-key", 
        type=str, 
        default=OPENAI_API_KEY, 
        help="API Key (OpenAI hoặc Local LLM provider)"
    )
    parser.add_argument(
        "--api-base", 
        type=str, 
        default=None, 
        help="Custom API Base URL (Dành cho Llama/Ollama/vLLM)"
    )
    parser.add_argument(
        "--limit", 
        type=int, 
        default=10, 
        help="Số lượng mẫu để test (0 = chạy toàn bộ)"
    )
    
    args = parser.parse_args()
    
    # Load API key từ args hoặc biến môi trường
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("❌ Lỗi: Cần cung cấp API Key qua đối số --api-key hoặc biến môi trường OPENAI_API_KEY")
        sys.exit(1)
        
    datasets_to_run = ["game24", "blocksworld"] if args.dataset == "all" else [args.dataset]
    
    # Chạy lần lượt các evaluator
    for ds_name in datasets_to_run:
        evaluator_class = EVALUATOR_MAP.get(ds_name)
        if not evaluator_class:
            print(f"❌ Không tìm thấy Evaluator cho dataset: {ds_name}")
            continue
            
        evaluator = evaluator_class(
            model=args.model,
            api_key=api_key,
            api_base=args.api_base,
            limit=args.limit
        )
        
        evaluator.run()

if __name__ == "__main__":
    main()
