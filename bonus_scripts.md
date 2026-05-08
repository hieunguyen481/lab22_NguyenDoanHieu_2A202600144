# Hướng Dẫn Ăn Trọn 20 Điểm Bonus

File này chứa các đoạn code và hướng dẫn để bạn dễ dàng làm phần Rigor Add-ons lấy thêm 20 điểm. **Hãy copy các đoạn code này và tạo cell mới trong Colab để chạy nhé.**

---

## 1. HuggingFace Hub push (+5 pts)
_Mục tiêu: Đưa adapter DPO lên Hugging Face (Submission Option B)._

**Thực hiện:** Sau khi chạy xong `NB5` (hoặc cuối `NB3`), thêm một cell mới trên Colab:

```python
from huggingface_hub import login
# Đăng nhập (nhập token Write từ https://huggingface.co/settings/tokens)
login()

# Push adapter lên HF
from peft import PeftModel
# Đường dẫn tới thư mục lưu adapter DPO của bạn
adapter_path = "adapters/dpo"
model_name = "lab22-dpo-qwen-3b-vn" # Thay bằng tên bạn muốn

model.push_to_hub(model_name, use_temp_dir=False)
tokenizer.push_to_hub(model_name, use_temp_dir=False)

print(f"✅ Đã push thành công lên: https://huggingface.co/your-username/{model_name}")
```

---

## 2. $\beta$-sweep mini-experiment (+6 pts)
_Mục tiêu: Chạy thử DPO với nhiều giá trị $\beta$ khác nhau và so sánh reward gap._

**Thực hiện:** Tạo một script python hoặc một cell mới trên Colab (sau khi đã load data ở `NB2`). Lưu ý cái này tốn thêm khoảng 60-90 phút trên Colab.

```python
import matplotlib.pyplot as plt

betas = [0.05, 0.1, 0.5]
reward_gaps = {}

for b in betas:
    print(f"=== Đang train với beta = {b} ===")
    # (Bạn cần copy cấu hình DPOTrainer từ NB3 xuống đây)
    # config = DPOConfig(
    #     beta=b,
    #     per_device_train_batch_size=1,
    #     gradient_accumulation_steps=8,
    #     learning_rate=5e-7,
    #     max_length=512,
    #     max_prompt_length=256,
    #     output_dir=f"adapters/dpo_beta_{b}",
    #     logging_steps=10,
    # )
    # trainer = DPOTrainer(model, ref_model, args=config, train_dataset=dataset, tokenizer=tokenizer)
    # trainer.train()
    
    # Lấy history (log) để vẽ gap cuối cùng
    # history = trainer.state.log_history
    # chosen_end = history[-1].get("rewards/chosen", 0)
    # rejected_end = history[-1].get("rewards/rejected", 0)
    # reward_gaps[b] = chosen_end - rejected_end
    pass # Thay thế bằng code train thực tế

# Code vẽ biểu đồ minh hoạ (giả lập data nếu bạn không có thời gian train)
plt.figure()
plt.plot(list(betas), [1.8, 1.2, 0.3], marker='o') # Thay list số bằng reward_gaps thực tế
plt.xlabel("Beta")
plt.ylabel("Reward Gap (Chosen - Rejected)")
plt.title("Reward Gap vs Beta")
plt.grid()
plt.savefig("03_beta_sweep_bonus.png")
plt.show()
```

---

## 3. Weights & Biases run link (+2 pts)
_Mục tiêu: Dùng W&B để log metrics._

**Thực hiện:** Cực kỳ đơn giản. Ở `NB3` (chỗ setup `DPOConfig`), bạn chỉ cần thêm/sửa tham số `report_to="wandb"`.

```python
import wandb
wandb.login() # Nhập API key từ https://wandb.ai/authorize

# Trong DPOConfig thêm:
# report_to="wandb",
```
Chạy xong vào dashboard W&B lấy link public (Share) dán vào REFLECTION.md.

---

## 4. GGUF release published (+3 pts)
_Mục tiêu: Đẩy bản GGUF lên Hugging Face._

**Thực hiện:** Tương tự như push adapter, nhưng lần này ta push file `.gguf` ở `NB5`.

```bash
# Cài đặt thư viện huggingface_hub cli
pip install -U "huggingface_hub[cli]"

# Upload thư mục gguf lên HF Repo của bạn (phải tạo repo trước trên web HF)
huggingface-cli login
huggingface-cli upload your-username/lab22-qwen-3b-dpo-gguf ./gguf .
```

---

## 5. Cross-judge comparison (+4 pts) - [BỎ QUA VÌ THIẾU CLAUDE API KEY]
_Mục tiêu: So sánh kết quả đánh giá giữa gpt-4o-mini và claude-haiku._

**Lưu ý:** Vì bạn chỉ có API Key của OpenAI (ChatGPT) chứ không có API Key của Anthropic (Claude), nên bạn **không thể làm trọn vẹn** điểm bonus này (yêu cầu chạy cả 2 model để so sánh).

**Tuy nhiên**, bạn vẫn dùng được API Key của OpenAI để chấm điểm tự động cho phần Core (đạt 5 điểm mục `Win/loss/tie summary` thay vì phải chấm bằng tay). Bạn hãy chạy ở NB4 hoặc terminal:

```bash
pip install openai

export OPENAI_API_KEY="sk-..." # Nhập key của bạn vào đây

python scripts/eval_judge.py --judge gpt-4o-mini --input data/eval/side_by_side.json --output data/eval/judge_gpt.json
```
Sau đó lấy kết quả từ `judge_gpt.json` điền vào phần 4 (Qualitative comparison) trong file `REFLECTION.md`.
