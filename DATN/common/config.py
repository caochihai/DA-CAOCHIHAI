import os

# --- API OpenAI ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL_NAME     = "gpt-4o-mini"       # Model duy nhất dùng xuyên suốt
MAX_TOKENS     = 1024
TEMPERATURE    = 0.0            # CoT baseline → deterministic hoàn toàn

# --- Sampling ---
SAMPLE_SIZE = 500               # Mỗi dataset lấy đúng 500 mẫu sau khi lọc
RANDOM_SEED = 42

# --- Paths ---
BASE_DIR     = os.path.dirname(os.path.dirname(__file__))
DATA_DIR     = os.path.join(BASE_DIR, "phase1_environment", "data")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
os.makedirs(DATA_DIR,    exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Dataset sources (HuggingFace dataset id) ---
GAME24_SOURCE      = "princeton-nlp/game_of_24"
PRONTOQA_SOURCE    = "andrewwang2/prontoqa"
BLOCKSWORLD_SOURCE = "planning-datasets/blocksworld"

# --- OpenAI token cost estimate (USD per 1M tokens, tháng 5/2025) ---
COST_INPUT_PER_M  = 2.50    # gpt-4o input
COST_OUTPUT_PER_M = 10.00   # gpt-4o output