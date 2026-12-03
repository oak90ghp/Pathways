"""在 WSL2 上用 Unsloth 做 Gemma 4 E4B 文本 QLoRA，再导出 Q4_K_M。"""

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

from filelock import FileLock, Timeout

import config


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_dataset(path, tokenizer, max_length, load_dataset):
    source = load_dataset("json", data_files=str(path), split="train")
    usable = []
    for row in source:
        prompt, answer = row["conversations"]
        if (prompt["from"], answer["from"]) != ("human", "gpt"):
            raise ValueError("训练集的每行必须依次有 human 和 gpt 两条消息。")
        messages = [{"role": "user", "content": prompt["value"]},
                    {"role": "assistant", "content": answer["value"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
        # 留住完整的回答，避免在代码或推导写到一半时截断。
        length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if length <= max_length:
            if "<|turn>user\n" not in text or "<|turn>model\n" not in text:
                raise ValueError("Gemma 4 对话模板发生变化，需要更新回答遮罩。")
            usable.append((length, text.removeprefix(tokenizer.bos_token or "<bos>")))
    print(f"保留 {len(usable)}/{len(source)} 条完整样本，长度上限 {max_length}。", flush=True)
    if not usable:
        raise ValueError("没有样本可以训练，请检查数据和 --max-seq-length。")
    return usable


def import_stack():
    # Unsloth 需要先于 Transformers / TRL 导入，才能安装它的省显存补丁。
    from unsloth import FastModel
    import torch
    from datasets import Dataset, load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only
    from unsloth.models.vision import offload_spare_embeddings

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要能在 WSL2 启用 CUDA 和 BF16 的 PyTorch。")
    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name()}，可用显存 {free / 2**30:.2f}/{total / 2**30:.2f} GiB。", flush=True)
    if free < 5 * 2**30:
        raise RuntimeError("当前空闲显存不足 5 GiB。请先卸载教师，并检查 llama-server 是否占用显存。")
    return (FastModel, torch, Dataset, load_dataset, SFTConfig, SFTTrainer,
            train_on_responses_only, offload_spare_embeddings)


def load_model(fast_model, torch, location, max_length):
    # 只加载用于文本训练的模块。让 Unsloth 按可用显存把大型冻结权重放到内存。
    return fast_model.from_pretrained(
        model_name=str(location), max_seq_length=max_length,
        dtype=torch.bfloat16, load_in_4bit=True, full_finetuning=False,
        use_gradient_checkpointing="unsloth", trust_remote_code=False,
        text_only=True, device_map={"": 0}, offload_layers="auto",
    )


def export_gguf(model, processor, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    # 先在独立临时目录量化。只有产物完整时才放到 Modelfile 指向的位置。
    with tempfile.TemporaryDirectory(prefix="pathways-gguf-") as directory:
        staging = Path(directory) / "merged"
        # 新版 Unsloth 将 GGUF 放在合并目录的同级目录，因此两者都放进临时目录。
        model.save_pretrained_gguf(str(staging), getattr(processor, "tokenizer", processor),
                                   quantization_method="q4_k_m")
        choices = [path for path in Path(directory).rglob("*.gguf")
                   if "q4_k_m" in path.name.lower() and "mmproj" not in path.name.lower()]
        if len(choices) != 1:
            raise RuntimeError(f"需要一个独立的 Q4_K_M GGUF，实际找到了 {len(choices)} 个。")
        with choices[0].open("rb") as handle:
            if handle.read(4) != b"GGUF":
                raise RuntimeError("导出文件不是有效的 GGUF。")
        pending = output.with_suffix(".gguf.partial")
        shutil.copyfile(choices[0], pending)
        pending.replace(output)
    print(f"已导出 {output}（{output.stat().st_size / 2**30:.2f} GiB）", flush=True)


def train(args):
    FastModel, torch, Dataset, load_dataset, SFTConfig, SFTTrainer, mask, offload = import_stack()
    adapter = args.work_dir / "adapter"
    if args.export_only:
        if not (adapter / "adapter_config.json").exists():
            raise ValueError(f"找不到完成训练的 LoRA 适配器：{adapter}")
        model, processor = load_model(FastModel, torch, adapter, args.max_seq_length)
        offload(model)
        export_gguf(model, processor, args.output)
        return

    setup = {"dataset_sha256": fingerprint(args.dataset), "student": args.student,
             "max_seq_length": args.max_seq_length, "epochs": args.epochs,
             "attention_only": args.attention_only, "smoke": args.smoke}
    setup_path = args.work_dir / "training.json"
    if setup_path.exists() and json.loads(setup_path.read_text(encoding="utf-8")) != setup:
        raise ValueError("训练数据或参数有变化，请用新的 --work-dir。")
    setup_path.write_text(json.dumps(setup) + "\n", encoding="utf-8")
    if (adapter / "adapter_config.json").exists() and not args.smoke:
        raise ValueError("目录内已有训练产物。可用 --export-only 重新导出，或用新目录重训。")
    model, processor = load_model(FastModel, torch, args.student, args.max_seq_length)
    tokenizer = getattr(processor, "tokenizer", processor)
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_audio_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=not args.attention_only,
        r=16, lora_alpha=16, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=config.SEED,
    )
    FastModel.for_training(model)
    # 某些预量化模型无法在加载前做显存规划。挂上 LoRA 后，把冻结的 PLE 大表卸载到内存。
    offload(model)
    for name, module in model.named_modules():
        if name.endswith(".embed_tokens_per_layer"):
            print(f"Gemma 4 逐层词嵌入位于 {module.weight.device}。", flush=True)
            break
    examples = prepare_dataset(args.dataset, tokenizer, args.max_seq_length, load_dataset)
    if args.smoke:
        # 重复最长的小样，使一次优化器更新包含 8 个前向和反向小批次。
        examples = [max(examples, key=lambda row: row[0])] * config.GRADIENT_ACCUMULATION
        print(f"验证样本长度 {examples[0][0]} tokens。", flush=True)
    dataset = Dataset.from_dict({"text": [text for _, text in examples]})
    checkpoints = args.work_dir / "checkpoints"
    options = SFTConfig(
        output_dir=str(checkpoints), dataset_text_field="text",
        max_length=args.max_seq_length, packing=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION,
        optim="paged_adamw_8bit", bf16=True, fp16=False,
        num_train_epochs=args.epochs, max_steps=1 if args.smoke else -1,
        learning_rate=1e-4, warmup_steps=0 if args.smoke else 0.03, lr_scheduler_type="cosine",
        max_grad_norm=0.3, logging_steps=1, logging_nan_inf_filter=False,
        save_strategy="no" if args.smoke else "steps",
        save_steps=25, save_total_limit=2, report_to="none",
        dataset_num_proc=1, dataloader_num_workers=0, seed=config.SEED,
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=options)
    trainer = mask(trainer, instruction_part="<|turn>user\n", response_part="<|turn>model\n")
    if not len(trainer.train_dataset) or not any(label != -100
                                                 for label in trainer.train_dataset[0]["labels"]):
        raise ValueError("应用回答遮罩之后没有训练目标，请检查分词和对话模板。")
    if args.smoke:
        from transformers import TrainerCallback

        class SmokeProgress(TrainerCallback):
            completed = 0

            def on_substep_end(self, args, state, control, **kwargs):
                self.completed += 1
                print(f"试跑反向传播 {self.completed}/{config.GRADIENT_ACCUMULATION}。", flush=True)

        trainer.add_callback(SmokeProgress())
    if args.resume:
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
        if checkpoint:
            print(f"从 {checkpoint} 恢复训练。", flush=True)
    else:
        checkpoint = None
        if any(checkpoints.glob("checkpoint-*")):
            raise ValueError("此目录有训练检查点，请加 --resume 或使用新的 --work-dir。")
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=checkpoint)
    if not math.isfinite(result.training_loss):
        raise RuntimeError(f"训练损失异常：{result.training_loss}")
    print(f"训练损失 {result.training_loss:.4f}，峰值 PyTorch 显存 "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB。", flush=True)
    if args.smoke:
        return
    with tempfile.TemporaryDirectory(prefix="adapter-", dir=args.work_dir) as directory:
        staged_adapter = Path(directory) / "adapter"
        model.save_pretrained(staged_adapter)
        processor.save_pretrained(staged_adapter)
        staged_adapter.rename(adapter)
    print(f"LoRA 已保存 → {adapter}", flush=True)
    if not args.skip_export:
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        export_gguf(model, processor, args.output)


def main():
    print("训练前请先在 Windows 执行 ollama stop gemma4:26b，给 8 GB 显卡腾空间。", flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=config.TRAIN_FILE)
    parser.add_argument("--student", default=config.STUDENT_MODEL)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output", type=Path, default=config.GGUF_FILE)
    parser.add_argument("--max-seq-length", type=int, default=config.MAX_SEQ_LENGTH)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, choices=[2, 3])
    parser.add_argument("--attention-only", action="store_true", help="显存紧张时只调注意力层")
    parser.add_argument("--resume", action="store_true", help="恢复最近的检查点")
    parser.add_argument("--smoke", action="store_true", help="只做一次优化器更新并报告显存")
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--export-only", action="store_true", help="使用已保存的适配器重新导出")
    export.add_argument("--skip-export", action="store_true", help="先把适配器保存下来")
    args = parser.parse_args()
    if not 128 <= args.max_seq_length <= config.MAX_SEQ_LENGTH:
        parser.error("--max-seq-length 需在 128 到 2048 之间。")
    if args.smoke and (args.resume or args.export_only):
        parser.error("--smoke 不能恢复训练或导出。")
    args.work_dir = args.work_dir or config.ROOT / ("training_smoke" if args.smoke else "training")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    # 不让本项目的教师与训练抢显存。跨 Windows / WSL 运行时还要用 ollama ps 确认卸载。
    try:
        with FileLock(str(config.ROOT / ".teacher.lock"), timeout=0):
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            # 本机 WSL 没有可用的 nvcc。默认跳过可选编译，仍用 CUDA 做训练。
            os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
            # 允许所有解码层重算激活，防止 WSL 把可用显存估得过高。
            os.environ.setdefault("UNSLOTH_GC_KEEP_LAYERS", "0")
            train(args)
    except Timeout:
        parser.exit(1, "本项目的教师或训练进程还在运行。\n")
    except KeyboardInterrupt:
        parser.exit(130, "\n已停止。正式训练可用 --resume 恢复。\n")
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        parser.exit(1, f"\n训练或导出失败：{error}\n")


if __name__ == "__main__":
    main()
