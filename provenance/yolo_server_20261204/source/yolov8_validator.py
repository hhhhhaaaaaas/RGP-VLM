import os
import sys
import time
import logging
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
import yaml
from typing import List, Dict, Tuple, Optional

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('yolov8_validation.log')
    ]
)
logger = logging.getLogger(__name__)

class YOLOv8Validator:
    """YOLOv8模型验证器"""
    
    def __init__(self, model_path: str, device: str = 'auto'):
        """
        初始化验证器
        
        Args:
            model_path: 模型文件路径
            device: 设备类型 ('cpu', 'cuda', 'auto')
        """
        self.model_path = model_path
        self.device = self._get_device(device)
        self.model = None
        self.results = None
        
    def _get_device(self, device: str) -> str:
        """获取可用设备"""
        if device == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            else:
                return 'cpu'
        return device
    
    def load_model(self) -> bool:
        """
        加载YOLOv8模型
        
        Returns:
            bool: 加载是否成功
        """
        try:
            if not os.path.exists(self.model_path):
                logger.error(f"模型文件不存在: {self.model_path}")
                return False
                
            logger.info(f"正在加载模型: {self.model_path}")
            self.model = YOLO(self.model_path)
            logger.info(f"模型加载成功，设备: {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            return False
    
    def validate_model_info(self) -> Dict:
        """
        验证模型基本信息
        
        Returns:
            Dict: 模型信息
        """
        if self.model is None:
            logger.error("模型未加载")
            return {}
            
        try:
            info = {
                'model_path': self.model_path,
                'model_type': type(self.model.model).__name__,
                'device': self.device,
                'input_size': getattr(self.model.model, 'imgsz', 'Unknown'),
                'num_classes': getattr(self.model.model, 'nc', 'Unknown'),
                'model_size': os.path.getsize(self.model_path) / (1024 * 1024),  # MB
            }
            
            logger.info("模型信息:")
            for key, value in info.items():
                logger.info(f"  {key}: {value}")
                
            return info
            
        except Exception as e:
            logger.error(f"获取模型信息失败: {str(e)}")
            return {}
    
    def test_inference(self, image_path: str, save_result: bool = True) -> Dict:
        """
        测试单张图片推理
        
        Args:
            image_path: 图片路径
            save_result: 是否保存结果图片
            
        Returns:
            Dict: 推理结果
        """
        if self.model is None:
            logger.error("模型未加载")
            return {}
            
        if not os.path.exists(image_path):
            logger.error(f"图片文件不存在: {image_path}")
            return {}
            
        try:
            logger.info(f"正在推理图片: {image_path}")
            start_time = time.time()
            
            # 执行推理
            results = self.model(image_path, device=self.device)
            inference_time = time.time() - start_time
            
            # 处理结果
            result = results[0]
            detections = []
            
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy()
                
                for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                    detection = {
                        'bbox': box.tolist(),
                        'confidence': float(conf),
                        'class_id': int(cls_id),
                        'class_name': self.model.names[int(cls_id)]
                    }
                    detections.append(detection)
            
            # 保存结果图片
            if save_result:
                output_path = f"result_{os.path.basename(image_path)}"
                result.save(output_path)
                logger.info(f"结果图片已保存: {output_path}")
            
            inference_result = {
                'image_path': image_path,
                'inference_time': inference_time,
                'num_detections': len(detections),
                'detections': detections,
                'fps': 1.0 / inference_time if inference_time > 0 else 0
            }
            
            logger.info(f"推理完成 - 检测数量: {len(detections)}, 耗时: {inference_time:.3f}s, FPS: {inference_result['fps']:.2f}")
            
            return inference_result
            
        except Exception as e:
            logger.error(f"推理失败: {str(e)}")
            return {}
    
    def batch_inference(self, image_dir: str, output_dir: str = "results") -> Dict:
        """
        批量推理测试
        
        Args:
            image_dir: 图片目录
            output_dir: 输出目录
            
        Returns:
            Dict: 批量推理结果
        """
        if self.model is None:
            logger.error("模型未加载")
            return {}
            
        if not os.path.exists(image_dir):
            logger.error(f"图片目录不存在: {image_dir}")
            return {}
            
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 支持的图片格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # 获取所有图片文件
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(image_dir).glob(f"*{ext}"))
            image_files.extend(Path(image_dir).glob(f"*{ext.upper()}"))
        
        if not image_files:
            logger.error(f"在目录 {image_dir} 中未找到图片文件")
            return {}
        
        logger.info(f"找到 {len(image_files)} 张图片，开始批量推理...")
        
        batch_results = {
            'total_images': len(image_files),
            'successful_inferences': 0,
            'failed_inferences': 0,
            'total_time': 0,
            'results': []
        }
        
        start_time = time.time()
        
        for i, image_path in enumerate(image_files):
            try:
                logger.info(f"处理图片 {i+1}/{len(image_files)}: {image_path.name}")
                
                # 执行推理
                result = self.model(str(image_path), device=self.device)
                
                # 保存结果
                output_path = os.path.join(output_dir, f"result_{image_path.name}")
                result[0].save(output_path)
                
                batch_results['successful_inferences'] += 1
                
            except Exception as e:
                logger.error(f"处理图片 {image_path.name} 失败: {str(e)}")
                batch_results['failed_inferences'] += 1
        
        batch_results['total_time'] = time.time() - start_time
        batch_results['avg_fps'] = batch_results['successful_inferences'] / batch_results['total_time'] if batch_results['total_time'] > 0 else 0
        
        logger.info(f"批量推理完成 - 成功: {batch_results['successful_inferences']}, 失败: {batch_results['failed_inferences']}, 总耗时: {batch_results['total_time']:.2f}s, 平均FPS: {batch_results['avg_fps']:.2f}")
        
        return batch_results
    
    def validate_on_dataset(self, dataset_path: str, dataset_format: str = 'yolo') -> Dict:
        """
        在数据集上验证模型
        
        Args:
            dataset_path: 数据集路径
            dataset_format: 数据集格式 ('yolo', 'coco')
            
        Returns:
            Dict: 验证结果
        """
        if self.model is None:
            logger.error("模型未加载")
            return {}
            
        try:
            logger.info(f"开始在数据集上验证模型: {dataset_path}")
            
            # 执行验证
            results = self.model.val(
                data=dataset_path,
                device=self.device,
                verbose=True
            )
            
            # 提取关键指标
            validation_results = {
                'mAP50': results.box.map50 if hasattr(results.box, 'map50') else 'N/A',
                'mAP50-95': results.box.map if hasattr(results.box, 'map') else 'N/A',
                'precision': results.box.mp if hasattr(results.box, 'mp') else 'N/A',
                'recall': results.box.mr if hasattr(results.box, 'mr') else 'N/A',
                'f1_score': results.box.f1 if hasattr(results.box, 'f1') else 'N/A',
                'total_time': getattr(results, 'speed', {}).get('inference', 'N/A') if hasattr(results, 'speed') else 'N/A'
            }
            
            logger.info("验证结果:")
            for metric, value in validation_results.items():
                logger.info(f"  {metric}: {value}")
            
            return validation_results
            
        except Exception as e:
            logger.error(f"数据集验证失败: {str(e)}")
            return {}
    
    def benchmark_performance(self, num_iterations: int = 100, input_size: Tuple[int, int] = (640, 640)) -> Dict:
        """
        性能基准测试
        
        Args:
            num_iterations: 测试迭代次数
            input_size: 输入图片尺寸
            
        Returns:
            Dict: 性能测试结果
        """
        if self.model is None:
            logger.error("模型未加载")
            return {}
            
        try:
            logger.info(f"开始性能基准测试 - 迭代次数: {num_iterations}, 输入尺寸: {input_size}")
            
            # 创建随机输入
            dummy_input = torch.randn(1, 3, input_size[0], input_size[1]).to(self.device)
            
            # 预热
            logger.info("预热中...")
            for _ in range(10):
                with torch.no_grad():
                    _ = self.model.model(dummy_input)
            
            # 性能测试
            times = []
            torch.cuda.synchronize() if self.device == 'cuda' else None
            
            start_time = time.time()
            
            for i in range(num_iterations):
                iter_start = time.time()
                
                with torch.no_grad():
                    _ = self.model.model(dummy_input)
                
                iter_time = time.time() - iter_start
                times.append(iter_time)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"完成 {i+1}/{num_iterations} 次迭代")
            
            torch.cuda.synchronize() if self.device == 'cuda' else None
            total_time = time.time() - start_time
            
            # 计算统计信息
            times = np.array(times)
            performance_results = {
                'num_iterations': num_iterations,
                'total_time': total_time,
                'avg_inference_time': np.mean(times),
                'min_inference_time': np.min(times),
                'max_inference_time': np.max(times),
                'std_inference_time': np.std(times),
                'avg_fps': 1.0 / np.mean(times),
                'max_fps': 1.0 / np.min(times),
                'input_size': input_size,
                'device': self.device
            }
            
            logger.info("性能测试结果:")
            for metric, value in performance_results.items():
                logger.info(f"  {metric}: {value}")
            
            return performance_results
            
        except Exception as e:
            logger.error(f"性能测试失败: {str(e)}")
            return {}

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLOv8l.pt 模型验证程序')
    parser.add_argument('--model', type=str, default='yolov8l.pt', help='模型文件路径')
    parser.add_argument('--device', type=str, default='auto', choices=['cpu', 'cuda', 'auto'], help='设备类型')
    parser.add_argument('--test_image', type=str, help='测试图片路径')
    parser.add_argument('--test_dir', type=str, help='测试图片目录')
    parser.add_argument('--dataset', type=str, help='验证数据集路径')
    parser.add_argument('--benchmark', action='store_true', help='运行性能基准测试')
    parser.add_argument('--output_dir', type=str, default='validation_results', help='输出目录')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 初始化验证器
    validator = YOLOv8Validator(args.model, args.device)
    
    # 加载模型
    if not validator.load_model():
        logger.error("模型加载失败，程序退出")
        return
    
    # 验证模型信息
    model_info = validator.validate_model_info()
    
    # 单张图片测试
    if args.test_image:
        logger.info("=" * 50)
        logger.info("单张图片推理测试")
        logger.info("=" * 50)
        result = validator.test_inference(args.test_image)
    
    # 批量图片测试
    if args.test_dir:
        logger.info("=" * 50)
        logger.info("批量图片推理测试")
        logger.info("=" * 50)
        batch_result = validator.batch_inference(args.test_dir, os.path.join(args.output_dir, 'batch_results'))
    
    # 数据集验证
    if args.dataset:
        logger.info("=" * 50)
        logger.info("数据集验证")
        logger.info("=" * 50)
        validation_result = validator.validate_on_dataset(args.dataset)
    
    # 性能基准测试
    if args.benchmark:
        logger.info("=" * 50)
        logger.info("性能基准测试")
        logger.info("=" * 50)
        benchmark_result = validator.benchmark_performance()
    
    logger.info("验证程序执行完成")

if __name__ == "__main__":
    main()