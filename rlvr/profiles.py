"""Build default GRPO and DAPO trainer configuration."""

_SHARED_FIELDS: dict = {
    "beta": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "importance_sampling_level": "token",
    "learning_rate": 2e-05,
    "logging_steps": 1,
    "max_completion_length": 128,
    "max_steps": 60,
    "num_generations": 8,
    "num_iterations": 2,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 8,
    "remove_unused_columns": False,
    "report_to": "none",
    "scale_rewards": "group",
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
}

_PROFILE_SETTINGS: dict[str, dict] = {
    "grpo": {
        "loss_type": "grpo",
        "epsilon": 0.2,
        "epsilon_high": 0.2,
        "mask_truncated_completions": False,
    },
    "dapo": {
        "loss_type": "dapo",
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,
    },
}

_REWARD_CALLBACKS: dict[str, list[str]] = {
    "grpo": ["correctness_reward", "format_reward"],
    "dapo": ["correctness_reward", "format_reward", "overlong_penalty"],
}


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    if name not in _PROFILE_SETTINGS:
        raise ValueError(f"Invalid profile name: {name!r}")
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("out_dir must be a non-empty string")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative int")

    config = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in _SHARED_FIELDS.items()
    }
    config["output_dir"] = out_dir
    config["seed"] = seed
    config["fp16"] = False
    config["bf16"] = False
    config.update(_PROFILE_SETTINGS[name])
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    if name not in _REWARD_CALLBACKS:
        raise ValueError(f"Invalid profile name: {name!r}")
    names = list(_REWARD_CALLBACKS[name])
    return names, [1.0] * len(names)
