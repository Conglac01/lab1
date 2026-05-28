import os
import time
import random
from typing import Any, Callable
from openai import OpenAI

# ---------------------------------------------------------------------------
# Estimated costs per 1K OUTPUT tokens (USD) — update if pricing changes
# ---------------------------------------------------------------------------
COST_PER_1K_OUTPUT_TOKENS = {
    "gpt-4o": 0.010,
    "gpt-4o-mini": 0.0006,
}

OPENAI_MODEL = "gpt-4o"
OPENAI_MINI_MODEL = "gpt-4o-mini"

# Khởi tạo OpenAI Client toàn cục
client = OpenAI()

# ---------------------------------------------------------------------------
# Task 1 — Call GPT-4o
# ---------------------------------------------------------------------------
def call_openai(
    prompt: str,
    model: str = OPENAI_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    start_time = time.time()
    
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens
    )
    
    latency_seconds = time.time() - start_time
    response_text = response.choices[0].message.content
    
    return response_text, latency_seconds


# ---------------------------------------------------------------------------
# Task 2 — Call GPT-4o-mini
# ---------------------------------------------------------------------------
def call_openai_mini(
    prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    return call_openai(
        prompt=prompt,
        model=OPENAI_MINI_MODEL,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens
    )


# ---------------------------------------------------------------------------
# Task 3 — Compare GPT-4o vs GPT-4o-mini
# ---------------------------------------------------------------------------
def compare_models(prompt: str) -> dict:
    gpt4o_response, gpt4o_latency = call_openai(prompt, model=OPENAI_MODEL)
    mini_response, mini_latency = call_openai_mini(prompt)
    
    # Tính toán chi phí chính xác theo công thức Hint của giảng viên
    words_count = len(gpt4o_response.split())
    gpt4o_cost_estimate = (words_count / 0.75) / 1000 * COST_PER_1K_OUTPUT_TOKENS["gpt-4o"]
    
    return {
        "gpt4o_response": gpt4o_response,
        "mini_response": mini_response,
        "gpt4o_latency": gpt4o_latency,
        "mini_latency": mini_latency,
        "gpt4o_cost_estimate": gpt4o_cost_estimate,
    }


# ---------------------------------------------------------------------------
# Task 4 — Streaming chatbot with conversation history
# ---------------------------------------------------------------------------
def streaming_chatbot() -> None:
    history = []
    print("Chatbot OpenAI Streaming đã sẵn sàng! (Gõ 'quit' hoặc 'exit' để thoát)")
    
    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["quit", "exit"]:
            print("Tạm biệt!")
            break
            
        history.append({"role": "user", "content": user_input})
        
        print("Bot: ", end="", flush=True)
        
        stream = client.chat.completions.create(
            model=OPENAI_MINI_MODEL,
            messages=history,
            stream=True
        )
        
        assistant_reply = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            print(delta, end="", flush=True)
            assistant_reply += delta
        print()
        
        history.append({"role": "assistant", "content": assistant_reply})
        # Giới hạn lịch sử chỉ lấy 3 lượt chat gần nhất theo yêu cầu bài Lab
        history = history[-3:]


# ---------------------------------------------------------------------------
# Bonus Task A — Retry with exponential backoff
# ---------------------------------------------------------------------------
def retry_with_backoff(
    fn: Callable,
    max_retries: int = 3,
    base_delay: float = 0.1,
) -> Any:
    delay = base_delay
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(delay)
            delay *= 2


# ---------------------------------------------------------------------------
# Bonus Task B — Batch compare
# ---------------------------------------------------------------------------
def batch_compare(prompts: list[str]) -> list[dict]:
    results = []
    for p in prompts:
        res = compare_models(p)
        res_copy = dict(res)
        res_copy["prompt"] = p
        results.append(res_copy)
    return results


# ---------------------------------------------------------------------------
# Bonus Task C — Format comparison table
# ---------------------------------------------------------------------------
def format_comparison_table(results: list[dict]) -> str:
    # Xây dựng tiêu đề bảng theo đúng format yêu cầu
    header = "Prompt | GPT-4o Response | Mini Response | GPT-4o Latency | Mini Latency\n"
    divider = "-" * 80 + "\n"
    table = header + divider
    
    for res in results:
        p = res.get("prompt", "")
        g_res = res.get("gpt4o_response", "").replace("\n", " ")
        m_res = res.get("mini_response", "").replace("\n", " ")
        g_lat = f"{res.get('gpt4o_latency', 0.0):.2f}s"
        m_lat = f"{res.get('mini_latency', 0.0):.2f}s"
        
        # Rút ngắn văn bản dài quá 40 ký tự bằng cách cắt chuỗi để bảng gọn gàng
        p_trunc = p[:37] + "..." if len(p) > 40 else p
        g_trunc = g_res[:37] + "..." if len(g_res) > 40 else g_res
        m_trunc = m_res[:37] + "..." if len(m_res) > 40 else m_res
        
        table += f"{p_trunc} | {g_trunc} | {m_trunc} | {g_lat} | {m_lat}\n"
        
    return table


# ---------------------------------------------------------------------------
# Entry point for manual testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pass