from ultralytics import YOLO
import os
import torch

# ---------- 打印可用 GPU 信息 ----------
def print_gpus():
    print("🔹 可用 GPU 列表:")
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        total_mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        print(f"[{i}] {name} | 总显存: {total_mem:.1f}GB | 已分配: {allocated:.1f}GB | 已保留: {reserved:.1f}GB")


# ---------- 训练函数 ----------
def train_yolo11x(
    data_path,
    epochs=100,
    batch_size=16,
    img_size=640,
    device='cuda:1',
    pretrained=True,
    project='runs/train',
    name='yolo11x_exp',
    lr0=0.01,
    weight_decay=0.0005,
    mosaic=0.5,
    val=True,
    save_period=10,
    close_mosaic=20,
    **kwargs
):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据集配置文件不存在: {data_path}")

    print_gpus()
    print(f"💻 当前训练使用 GPU: {device}")
    print(f"📈 初始学习率 (lr0): {lr0}")

    model = YOLO('yolo11x.pt' if pretrained else 'yolo11x.yaml')

    # ✅ 定义回调函数：每个 epoch 打印当前学习率
    def on_fit_epoch_end(trainer):
        # 从优化器中取当前学习率
        current_lr = trainer.optimizer.param_groups[0]['lr']
        print(f"📊 Epoch {trainer.epoch + 1}/{epochs} | 当前学习率: {current_lr:.6f}")

    # 注册回调
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    results = model.train(
        data=data_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        project=project,
        name=name,
        lr0=lr0,
        weight_decay=weight_decay,
        mosaic=mosaic,
        val=val,
        save_period=save_period,
        close_mosaic=close_mosaic,
        **kwargs
    )

    save_dir = results.save_dir
    best_weights = os.path.join(save_dir, "weights", "best.pt")
    last_weights = os.path.join(save_dir, "weights", "last.pt")

    metrics = model.val()
    metrics_dict = metrics.results_dict

    return {
        "best_weights": best_weights,
        "last_weights": last_weights,
        "metrics": metrics_dict
    }


# ---------- 主函数 ----------
if __name__ == '__main__':
    device = torch.device(2)   
    try:
        dataset_yaml = r'/home/autogpt/yolo/dataset.yaml'

        train_results = train_yolo11x(
            data_path=dataset_yaml,
            epochs=100,
            batch_size=16,
            img_size=640,
            device=device,
            project='my_yolo11x_train',
            name='exp44',
            lr0=0.001,
            save_period=10,
            close_mosaic=20,
            mosaic=0.5,
        )
#device='cuda:3',
        print("✅ 训练完成!")
        print(f"最佳权重路径: {train_results['best_weights']}")
        print(f"最后权重路径: {train_results['last_weights']}")
        print("📊 训练指标:")
        print(train_results['metrics'])

    except Exception as e:
        print(f"❌ 训练出错: {str(e)}")
